"""Rank-synchronous MAGI body residual reuse and read-only Layer 0 calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from magi2_gb10.runtime.snapshot import Snapshot, extrapolation
import torch.distributed as dist


@dataclass(frozen=True)
class MagCacheConfig:
    enabled: bool = False
    thresh: float = 0.16
    max_skips: int = 0
    max_consec: int = 1
    protected_steps: tuple[int, ...] = (0, 1, 2, 3, 14, 15)
    allowed_steps: tuple[int, ...] = tuple(range(4, 14))
    video_coeff: float = 0.80
    max_ratio: float = 2.0
    feedback: float = 0.70
    pressure_test: bool = False
    gamma_clamp: tuple[float, float] = (0.85, 1.15)

    def __post_init__(self):
        if not (
            0 <= self.video_coeff <= 1
            and 0 < self.max_ratio <= 2
            and 0 <= self.feedback <= 1
        ):
            raise ValueError("Bad temporal coefficients")
        if self.max_consec != 1 or not 0 <= self.max_skips <= 4:
            raise ValueError("At most four isolated skips")
        if not (
            0 <= self.thresh < 1 and 0 < self.gamma_clamp[0] <= 1 <= self.gamma_clamp[1]
        ):
            raise ValueError("Invalid drift budget or magnitude clamp")
        if not {0, 1, 2, 3, 14, 15}.issubset(self.protected_steps):
            raise ValueError("Unprotected early/late step")


class MagCacheState:
    def __init__(self, cfg: MagCacheConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.step = self.total_skips = self.consec_skips = 0
        self.history = []
        self.free()

    def free(self):
        self.prev_probe = self.prev_probe_norms = self.cached_res = self.older = None
        self.last_active = self.prior_step = self.older_step = None
        self.peak_bytes = 0

    def bytes_used(self):
        return sum(
            x.nbytes
            for x in (self.prev_probe, self.cached_res, self.older)
            if x is not None
        )

    def need_residual(self):
        if self.cfg.pressure_test:
            return True
        # Keep two full-step samples before an allowed skip. A skip between them
        # can widen the interval to three steps, handled by carrying the last one.
        return (
            any(0 < s - self.step <= 3 for s in self.cfg.allowed_steps)
            and self.total_skips < self.cfg.max_skips
        )

    def release_for_refresh(self, probe, sizes):
        self.older = None
        self.prev_probe = None
        self.prev_probe = Snapshot(probe, sizes[0])
        self.prev_probe_norms = self._current
        self.last_active = self.step
        if not self.need_residual():
            self.cached_res = None
            self.prior_step = None

    def should_skip(self, probe, sizes):
        # Only one rank may have audio. Every rank participates in both
        # reductions, including those with no local audio, text or video rows.
        if not self.cfg.enabled or len(sizes) != 3 or sum(sizes) != len(probe):
            raise ValueError("Unexpected Layer-0 calibration call")
        if self.step != len(self.history) or not 0 <= self.step < 16:
            raise ValueError("Out-of-order denoising step")
        prev = self.prev_probe
        stats = torch.zeros((3, 2), dtype=torch.float32, device=probe.device)
        pos = 0
        for m, count in enumerate(sizes):
            for j in range(pos, pos + count, 1024):
                sl = slice(j, min(j + 1024, pos + count))
                x = probe[sl].float()
                stats[m, 0].add_(torch.sum(x.square()))
                if prev is not None:
                    stats[m, 1].add_(
                        torch.sum(x.sub_(prev.read(sl.start, sl.stop)).square())
                    )
                del x
            pos += count
        if dist.is_initialized():
            dist.all_reduce(stats)
        sq = stats.cpu().tolist()
        if not all(math.isfinite(n) for pair in sq for n in pair):
            raise FloatingPointError("Nonfinite Layer-0 probe")
        cur = [math.sqrt(x[0]) for x in sq]
        old = self.prev_probe_norms
        gamma = [1.0, 1.0]
        errs = [None] * 3
        rel = None
        budget = None
        if old is not None:
            rel = math.sqrt(sum(x[1] for x in sq)) / max(math.hypot(*old), 1e-8)
            errs = [math.sqrt(x[1]) / max(n, 1e-8) for x, n in zip(sq, old)]
            lo, hi = self.cfg.gamma_clamp
            gamma = [
                max(lo, min(hi, c / p)) if p > 1e-6 else 1.0
                for c, p in zip(cur[:2], old[:2])
            ]
            # A quiet/drifting audio track cannot hide behind ~100k visual rows.
            budget = max(rel, errs[0], errs[1])
        cfg = self.cfg
        skip = bool(
            budget is not None
            and self.cached_res is not None
            and self.older is not None
            and self.step not in cfg.protected_steps
            and self.step in cfg.allowed_steps
            and self.total_skips < cfg.max_skips
            and self.consec_skips < cfg.max_consec
            and budget <= cfg.thresh
        )
        if dist.is_initialized():
            flag = probe.new_tensor([int(skip)], dtype=torch.int32)
            dist.all_reduce(flag)
            if flag.item() not in (0, dist.get_world_size()):
                raise RuntimeError("Divergent MagCache decisions")
        self.history.append(
            {
                "step": self.step,
                "skipped": skip,
                "rel_err": rel,
                "video_err": errs[0],
                "audio_err": errs[1],
                "text_err": errs[2],
                "budget": budget,
                "gamma_v": gamma[0],
                "gamma_a": gamma[1],
                "reference_step": getattr(self, "last_active", None)
                if old is not None
                else None,
            }
        )
        self._current = cur
        if skip:
            self.total_skips += 1
            self.consec_skips += 1
        return skip, rel, *gamma

    def update_cache(self, body_residual, sizes):
        if self.need_residual():
            if body_residual is None or body_residual.shape != self.prev_probe.shape:
                raise ValueError("Missing body snapshot")
            self.older, self.older_step = self.cached_res, self.prior_step
            self.cached_res = Snapshot(body_residual, sizes[0])
            self.prior_step = self.step
        self.peak_bytes = max(self.peak_bytes, self.bytes_used())
        self.history[-1]["snapshot_bytes"] = self.bytes_used()
        self.consec_skips = 0

    def apply_cached(self, hidden, sizes, gamma_v, gamma_a):
        if (
            self.cached_res is None
            or self.older is None
            or hidden.shape != self.cached_res.shape
        ):
            raise ValueError("Stale residual")
        ratio = extrapolation(
            self.times, self.older_step, self.prior_step, self.step, self.cfg.max_ratio
        )
        damp = ratio * self.cfg.video_coeff
        self.history[-1].update(
            ratio=ratio,
            coeff=damp,
            older_step=self.older_step,
            snapshot_bytes=self.bytes_used(),
        )
        # Stable modality sort keeps generated rows before image refs within the video group.
        # Do not extrapolate the held KF01, reference, audio, text or padding rows.
        lo = max(0, min(sizes[0], self.anchor_rows - self.start))
        hi = max(lo, min(sizes[0], self.video_rows - self.start))
        for left, right, scale, predict in [
            (0, lo, gamma_v, False),
            (lo, hi, 1.0, True),
            (hi, sizes[0], gamma_v, False),
            (sizes[0], sizes[0] + sizes[1], gamma_a, False),
            (sum(sizes[:2]), sum(sizes), 1.0, False),
        ]:
            for a in range(left, right, 512):
                b = min(a + 512, right)
                if a >= sizes[0]:
                    hidden[a:b].add_(
                        self.cached_res.tail[a - sizes[0] : b - sizes[0]], alpha=scale
                    )
                else:
                    z = self.cached_res.read(a, b)
                    if predict:
                        z.add_(z - self.older.read(a, b), alpha=damp)
                    hidden[a:b].copy_(z.mul_(scale).add_(hidden[a:b]))
                    del z
        self.older = None
        return hidden
