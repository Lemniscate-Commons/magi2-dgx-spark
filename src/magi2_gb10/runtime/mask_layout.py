# SPDX-License-Identifier: Apache-2.0
"""Device-independent MAGI block policy. Each packed row uses one little-endian bit per KV tile."""

from dataclasses import dataclass

BM = 128
BN = 64
BOUNDARIES = (0, 1, 38, 39)


@dataclass(frozen=True)
class SparseConfig:
    # Older staged callers retain their BF16 defaults. The unified CLI supplies a profile.
    enabled: bool = True
    keep_frac: float = 0.25
    dense_steps: tuple[int, ...] = (0, 1)
    local_frames: int = 1
    ref_min_blocks: int = 128
    min_tokens: int = 16384
    protect_all_refs: bool = False
    protect_id_refs: bool = False
    backend: str = "bf16"
    sparse_backend: str = "bf16"
    exact_steps: tuple[int, ...] = (0, 1, 15)
    steps: int = 16
    tail_sage: int = 0

    def __post_init__(self):
        if not (
            0 < self.keep_frac <= 1
            and self.local_frames >= 0
            and self.ref_min_blocks >= 0
            and self.min_tokens >= 0
        ):
            raise ValueError("Invalid sparse limits")
        if self.backend not in ("bf16", "sage") or self.sparse_backend not in ("bf16", "c1", "a"):
            raise ValueError("Unknown attention backend")
        if self.steps < 1 or self.tail_sage not in (0, 36):
            raise ValueError("Invalid step count or tail override")
        if self.tail_sage and (self.backend != "sage" or self.steps - 1 not in self.dense_steps):
            raise ValueError("The Sage tail needs a dense final step and the Sage backend")
        if self.protect_id_refs and self.protect_all_refs:
            raise ValueError("Choose one reference policy")

    def route(self, step: int, layer: int, sparse: bool) -> str:
        if not self.enabled or self.keep_frac == 1:
            return "dense_bf16"
        if sparse:
            return "sparse_" + self.sparse_backend
        if (
            self.backend == "sage"
            and step in self.dense_steps
            and (step not in self.exact_steps or (self.tail_sage and step == self.steps - 1))
            and layer not in BOUNDARIES
        ):
            return "dense_sage"
        return "dense_bf16"


def _range(first: int, end: int) -> int:
    return ((1 << (end - first)) - 1) << first if end > first else 0


def _intersections(start: int, end: int) -> int:
    return _range(start // BN, (end + BN - 1) // BN) if end > start else 0


class MaskLayout:
    """Build the exact same mask for CPU checks and device upload.

    Both references keep intersecting boundary tiles for self attention.
    For a unique quota, the earlier reference owns a shared edge.
    """

    def __init__(
        self, *, valid, video_tokens, audio_tokens, text_tokens, frame_tokens, num_frames, ref_spans, cfg
    ):
        if (
            valid < 1
            or min(video_tokens, audio_tokens, text_tokens, frame_tokens, num_frames) < 0
            or frame_tokens * num_frames != video_tokens
        ):
            raise ValueError("Invalid video sequence")
        self.V, self.A, self.L = video_tokens, audio_tokens, text_tokens
        self.at_start = video_tokens
        self.at_end = video_tokens + audio_tokens + text_tokens
        self.valid = valid
        self.cfg = cfg
        self.ref_spans = tuple(ref_spans)
        self.frame_tokens = frame_tokens
        cursor = self.at_end
        for start, end in self.ref_spans:
            if start != cursor or not start < end <= valid:
                raise ValueError("Non-contiguous reference spans")
            cursor = end
        if cursor != valid:
            raise ValueError("Missing reference span")
        self.nbM = (valid + BM - 1) // BM
        self.nbN = (valid + BN - 1) // BN
        self.padM = self.nbM * BM - valid
        self.padN = self.nbN * BN - valid
        self.video_m = (video_tokens + BM - 1) // BM
        self.at_m_lo = self.video_m
        self.at_m_hi = self.at_end // BM
        refs = _intersections(self.at_end, valid)
        self.ref_count = refs.bit_count()
        common = (
            _intersections(self.at_start, self.at_end)
            | _intersections(0, min(self.V, frame_tokens))
            | (1 << (self.nbN - 1))
        )
        if cfg.protect_all_refs:
            common |= refs
        self.identity_range = None
        identity = 0
        self.quota_groups = []
        if cfg.protect_id_refs and self.ref_spans:
            stop = self.ref_spans[min(2, len(self.ref_spans)) - 1][1]
            self.identity_range = (self.at_end // BN, (stop + BN - 1) // BN)
            identity = _range(*self.identity_range)
            for group, (start, end) in enumerate(self.ref_spans[2:], 2):
                left, right = (start + BN - 1) // BN, (end + BN - 1) // BN
                if left < right:
                    self.quota_groups.append((group, left, right, min(12, right - left)))
        self.video_dynamic = 32 if self.quota_groups else 0
        self.ref_quota = 0 if cfg.protect_all_refs else min(cfg.ref_min_blocks, self.ref_count)
        own = [(lo, hi, _intersections(lo, hi)) for lo, hi in self.ref_spans]
        rows = []
        required = []
        floors = []
        for m in range(self.nbM):
            start = m * BM
            stop = min(start + BM, valid)
            mask = common
            if start < self.V:
                # 3600 tokens per 720p frame straddle 64- and 128-token tiles.
                lo = max(0, start // frame_tokens - cfg.local_frames)
                hi = min(num_frames, (min(stop, self.V) - 1) // frame_tokens + 1 + cfg.local_frames)
                mask |= _intersections(lo * frame_tokens, hi * frame_tokens) | identity
            if stop > self.at_end:
                for lo, hi, cols in own:
                    if start < hi and stop > lo:
                        mask |= cols
            present = (mask & refs).bit_count()
            if start < self.V and self.video_dynamic:
                deficit = sum(
                    max(0, floor - (mask & _range(a, b)).bit_count()) for _, a, b, floor in self.quota_groups
                )
                extra = min(self.ref_count - present, deficit + self.video_dynamic)
            else:
                extra = max(0, self.ref_quota - present)
            rows.append(mask)
            required.append(mask.bit_count() + extra)
            floors.append(present + extra)
        self.max_mandatory = max(r.bit_count() for r in rows)
        self.required = max(required)
        reserve = 0 if cfg.protect_all_refs else 32
        self.k_sel = min(
            self.nbN, max(self.required, self.max_mandatory + reserve, round(self.nbN * cfg.keep_frac))
        )
        self.rows = tuple(rows)
        self.floors = tuple(floors)
        self.step = 0

    @property
    def identity_blocks(self):
        return self.identity_range[1] - self.identity_range[0] if self.identity_range else 0

    def packed(self) -> bytearray:
        nbytes = (self.nbN + 7) // 8
        return bytearray().join(bits.to_bytes(nbytes, "little") for bits in self.rows)

    def is_sparse_step(self) -> bool:
        return (
            self.cfg.enabled
            and self.valid >= self.cfg.min_tokens
            and self.step not in self.cfg.dense_steps
            and self.k_sel < self.nbN
        )
