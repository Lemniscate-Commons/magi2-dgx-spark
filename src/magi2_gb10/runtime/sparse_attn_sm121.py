"""Multimodal-Protected Block-Sparse FlashAttention for MAGI-2 on Blackwell SM121.

Design:
- Steps in `dense_steps` (default {0, 1}) use exact dense FlashAttention to lock global
  composition, multi-shot choreography, facial identity, and audio beat structure.
- On sparse steps, every Audio and Text query row runs 100% EXACT dense FlashAttention
  (<2% of sequence rows) while generated Video and Reference queries run a branchless,
  per-Q-head (H=16) BF16 Triton Block-Sparse FlashAttention kernel with fused MAGI-2
  attention-sink rescaling (natural-log LSE via base-2 exp2/log2).
- Mandatory protected KV blocks (never dropped):
  * 100% of Audio KV blocks
  * 100% of Text KV blocks
  * 100% of First-frame (I2V anchor) KV blocks
  * Local temporal window [t - local_frames, t + local_frames] for every video query
  * Self-reference blocks for every reference query
  * Final partial tail KV block
  * Guaranteed minimum top-scoring reference-image KV blocks per Q-head
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

BM = 128
BN = 64
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@triton.jit
def _bsa_branchless_kernel(
    Q,
    K,
    V,
    SINKS,
    OUT,
    IDX,
    CNT,
    stride_qs,
    stride_qh,
    stride_ks,
    stride_kg,
    stride_vs,
    stride_vg,
    stride_os,
    stride_oh,
    stride_ih,
    stride_im,
    stride_ch,
    S_VALID,
    GQA: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_SCALE: tl.constexpr,
    LN2_CONST: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    n_blocks = tl.load(CNT + pid_h * stride_ch + pid_m)
    if n_blocks <= 0:
        return

    pid_g = pid_h // GQA
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < S_VALID

    q = tl.load(
        Q + offs_m[:, None] * stride_qs + pid_h * stride_qh + offs_d[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )
    idx_base = IDX + pid_h * stride_ih + pid_m * stride_im

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    offs_n0 = tl.arange(0, BLOCK_N)
    k_base = K + pid_g * stride_kg
    v_base = V + pid_g * stride_vg

    for bi in range(0, n_blocks):
        blk = tl.load(idx_base + bi)
        offs_n = blk * BLOCK_N + offs_n0
        k = tl.load(k_base + offs_n[None, :] * stride_ks + offs_d[:, None])
        qk = tl.dot(q, k) * QK_SCALE
        qk = tl.where(offs_n[None, :] < S_VALID, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :])
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    lse_nat = (m_i + tl.math.log2(l_i)) * LN2_CONST
    sink_h = tl.load(SINKS + pid_h)
    w_sink = tl.sigmoid(lse_nat - sink_h)
    out = (acc / l_i[:, None]) * w_sink[:, None]
    tl.store(
        OUT + offs_m[:, None] * stride_os + pid_h * stride_oh + offs_d[None, :],
        out.to(tl.bfloat16),
        mask=mask_m[:, None],
    )


@triton.jit
def _sink_scale_kernel(Y, L, S, H: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    ptr = Y + (t * H + h) * D + tl.arange(0, D)
    w = tl.sigmoid(tl.load(L + h * STRIDE + t) - tl.load(S + h))
    tl.store(ptr, tl.load(ptr).to(tl.float32) * w)


@dataclass
class SparseConfig:
    enabled: bool = True
    keep_frac: float = 0.25
    dense_steps: tuple[int, ...] = (0, 1)
    local_frames: int = 1
    ref_min_blocks: int = 128
    min_tokens: int = 16384
    protect_all_refs: bool = False


class SparsePlan:
    """Precomputed static multimodal block mask for a single MAGI-2 request sequence."""

    def __init__(
        self,
        *,
        valid: int,
        video_tokens: int,
        audio_tokens: int,
        text_tokens: int,
        frame_tokens: int,
        num_frames: int,
        ref_spans: list[tuple[int, int]],
        cfg: SparseConfig,
        device: torch.device,
    ) -> None:
        if not (
            0 < cfg.keep_frac <= 1 and cfg.local_frames >= 0 and cfg.ref_min_blocks >= 0
        ):
            raise ValueError("Invalid sparse configuration")
        if (
            valid < 1
            or min(video_tokens, audio_tokens, text_tokens) < 0
            or frame_tokens * num_frames != video_tokens
        ):
            raise ValueError("Invalid sequence geometry")
        cursor = video_tokens + audio_tokens + text_tokens
        for lo, hi in ref_spans:
            if lo != cursor or hi <= lo or hi > valid:
                raise ValueError("Reference spans must partition the suffix")
            cursor = hi
        if cursor != valid:
            raise ValueError("Unaccounted rows")
        self.ref_spans = tuple(ref_spans)
        self.frame_tokens = frame_tokens
        self.valid = valid
        self.V = video_tokens
        self.A = audio_tokens
        self.L = text_tokens
        self.at_start = video_tokens
        self.at_end = video_tokens + audio_tokens + text_tokens
        self.cfg = cfg

        self.nbM = (valid + BM - 1) // BM
        self.nbN = (valid + BN - 1) // BN
        self.padM = self.nbM * BM - valid
        self.padN = self.nbN * BN - valid

        # Q-blocks strictly inside [at_start, at_end) are skipped by Triton and filled by dense FA.
        self.at_m_lo = (self.at_start + BM - 1) // BM
        self.at_m_hi = self.at_end // BM

        # Build static mandatory KV mask [nbM, nbN]
        mand = torch.zeros((self.nbM, self.nbN), dtype=torch.bool, device=device)

        # 1. Always protect Audio + Text KV blocks
        if self.at_end > self.at_start:
            k_at_lo = self.at_start // BN
            k_at_hi = (self.at_end + BN - 1) // BN
            mand[:, k_at_lo:k_at_hi] = True

        # 2. Always protect first latent frame (I2V anchor)
        if frame_tokens > 0 and video_tokens > 0:
            k_f0_hi = (min(frame_tokens, video_tokens) + BN - 1) // BN
            mand[:, :k_f0_hi] = True

        # 3. Always protect final tail KV block
        mand[:, self.nbN - 1] = True

        # 4. Local temporal window [t - local_frames, t + local_frames] for video queries
        if frame_tokens > 0 and video_tokens > 0:
            m_vid_hi = (video_tokens + BM - 1) // BM
            for m in range(m_vid_hi):
                r0 = m * BM
                r1 = min(video_tokens - 1, (m + 1) * BM - 1)
                t0 = max(0, r0 // frame_tokens - cfg.local_frames)
                t1 = min(num_frames - 1, r1 // frame_tokens + cfg.local_frames)
                k0 = (t0 * frame_tokens) // BN
                k1 = (min(video_tokens, (t1 + 1) * frame_tokens) + BN - 1) // BN
                mand[m, k0:k1] = True

        # 5. Reference spans: self-ref always protected; optionally all refs protected
        ref_cols = torch.zeros(self.nbN, dtype=torch.bool, device=device)
        for rs, re in ref_spans:
            if re <= rs:
                continue
            kr0 = rs // BN
            kr1 = (re + BN - 1) // BN
            ref_cols[kr0:kr1] = True
            if cfg.protect_all_refs:
                mand[:, kr0:kr1] = True
            else:
                mr0 = rs // BM
                mr1 = (re + BM - 1) // BM
                mand[mr0:mr1, kr0:kr1] = True

        self.mandatory_mask = mand  # [nbM, nbN]
        self.ref_col_indices = ref_cols.nonzero(
            as_tuple=False
        ).flatten()  # [N_ref_blks]
        self.max_mandatory = int(mand.sum(dim=1).max().item())

        # Reserve enough room for the quota even on short clips. Mandatory
        # ref blocks count towards the quota, so a row cannot starve its own image.
        self.ref_quota = (
            0
            if cfg.protect_all_refs
            else min(cfg.ref_min_blocks, self.ref_col_indices.numel())
        )
        extra = (self.ref_quota - mand[:, ref_cols].sum(1)).clamp_min(0)
        minimum = int((mand.sum(1) + extra).max().item())
        self.k_sel = min(
            self.nbN,
            max(minimum, self.max_mandatory + 32, round(self.nbN * cfg.keep_frac)),
        )

        # Precompute CNT template [nbM] (0 for pure Audio+Text blocks, k_sel elsewhere)
        cnt_1d = torch.full((self.nbM,), self.k_sel, dtype=torch.int32, device=device)
        if self.at_m_hi > self.at_m_lo:
            cnt_1d[self.at_m_lo : self.at_m_hi] = 0
        self.cnt_1d = cnt_1d
        self.step = 0

    def is_sparse_step(self) -> bool:
        if not self.cfg.enabled:
            return False
        if self.valid < self.cfg.min_tokens:
            return False
        if self.step in self.cfg.dense_steps:
            return False
        return self.k_sel < self.nbN

    @classmethod
    def from_sequence(cls, seq, cfg: SparseConfig) -> "SparsePlan":
        T, H_lat, W_lat = seq.grid
        frame_tokens = H_lat * W_lat
        V = seq.V
        A = seq.A
        L = int(seq.text.shape[0] - (seq.total - seq.valid))
        # Reconstruct exact reference spans from seq.coords / valid
        # Note: seq.static_x has [V, A, L, ref_audios..., ref_images..., ref_videos...]
        # We derive spans directly from seq.coords group IDs after V + A + L!
        ref_spans: list[tuple[int, int]] = []
        ref_start = V + A + L
        if ref_start < seq.valid:
            groups = seq.coords[ref_start : seq.valid, 0].to(torch.int64)
            changes = (groups[1:] != groups[:-1]).nonzero(as_tuple=False).flatten() + 1
            edges = [0] + changes.tolist() + [len(groups)]
            for a, b in pairwise(edges):
                ref_spans.append((ref_start + a, ref_start + b))
        if L < 0 or len(seq.coords) != seq.total:
            raise ValueError("Inconsistent text padding or coordinates")
        # The benchmark contains only image references. A reference audio
        # suffix would need another exact query range. Fall back to dense.
        from inference.model.magi2 import AUDIO

        if (seq.modality[ref_start : seq.valid] == AUDIO).any().item():
            from dataclasses import replace

            cfg = replace(cfg, enabled=False)
        return cls(
            valid=seq.valid,
            video_tokens=V,
            audio_tokens=A,
            text_tokens=L,
            frame_tokens=frame_tokens,
            num_frames=T,
            ref_spans=ref_spans,
            cfg=cfg,
            device=seq.device,
        )


def dense_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact baseline dense FlashAttention + MAGI-2 sink rescaling."""
    S, H, D = q.shape
    y, lse, *_ = torch.ops.aten._flash_attention_forward.default(
        q[None],
        k[None],
        v[None],
        None,
        None,
        S,
        k.shape[0],
        0.0,
        False,
        False,
        scale=scale,
    )
    y = y[0].contiguous()
    if lse.stride(-1) != 1 or lse.shape[-1] < S:
        raise ValueError("Flash LSE layout changed")
    _sink_scale_kernel[(S, H)](y, lse, sinks, H, D, lse.stride(1), num_warps=1)
    return y


def _mean_pool_blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    """Zero-copy mean pooling of x [S, H, D] into [H, ceil(S/block), D] without copying the full tensor."""
    S, H, D = x.shape
    full = S // block
    rem = S - full * block
    if rem == 0:
        return x.view(full, block, H, D).mean(dim=1).permute(1, 0, 2).contiguous()
    main = x[: full * block].view(full, block, H, D).mean(dim=1)  # [full, H, D]
    tail = x[full * block :].mean(dim=0, keepdim=True)  # [1, H, D]
    return torch.cat([main, tail], dim=0).permute(1, 0, 2).contiguous()


def _select_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    plan: SparsePlan,
) -> torch.Tensor:
    """Per-Q-head Smooth-K block importance scoring + mandatory multimodal protection."""
    H = q.shape[1]
    G = k.shape[1]
    gqa = H // G

    # Mean-pool Q [H, nbM, D] and Smooth-K mean-pool K [G, nbN, D] (zero full-tensor copy!)
    q_pool = _mean_pool_blocks(q, BM)
    k_pool = _mean_pool_blocks(k, BN)
    k_pool = k_pool - k_pool.mean(dim=1, keepdim=True)
    k_exp = k_pool.repeat_interleave(gqa, dim=0)  # [H, nbN, D]

    # Mean-pooled, per-query-head block scores [H, nbM, nbN].
    scores = torch.bmm(q_pool, k_exp.transpose(1, 2))
    del q_pool, k_pool, k_exp

    # Reserve +inf for the protected union. Prevent NaN or unusually high
    # block scores from displacing mandatory columns in either top-k.
    cap = torch.finfo(scores.dtype).max
    scores.nan_to_num_(nan=-cap, posinf=cap, neginf=-cap)
    scores.masked_fill_(plan.mandatory_mask.unsqueeze(0), math.inf)

    # Include the top quota (including mandatory references) per head and row.
    if plan.ref_quota > 0:
        ref_cols = plan.ref_col_indices
        ref_scores = scores.index_select(2, ref_cols)  # [H, nbM, N_ref]
        top_ref_local = ref_scores.topk(plan.ref_quota, dim=-1, sorted=False).indices
        top_ref_global = ref_cols[top_ref_local]
        scores.scatter_(2, top_ref_global, math.inf)
        del ref_scores, top_ref_local, top_ref_global

    idx = (
        scores.topk(plan.k_sel, dim=-1, sorted=False)
        .indices.to(torch.int32)
        .contiguous()
    )
    del scores
    return idx


def sparse_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    plan: Optional[SparsePlan],
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Drop-in replacement for MAGI-2 attention + sink rescaling."""
    S, H, D = q.shape
    G = k.shape[1]
    if (
        q.ndim != 3
        or k.shape != v.shape
        or k.shape != (S, G, D)
        or G == 0
        or H % G
        or tuple(sinks.shape) != (H,)
        or D != 128
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or not sinks.is_contiguous()
        or any(t.stride(-1) != 1 or t.device != q.device for t in (k, v, q, sinks))
        or (plan is not None and S != plan.valid)
    ):
        raise ValueError("Unexpected MAGI attention layout")
    if scale is None:
        scale = D**-0.5

    if plan is None or not plan.is_sparse_step():
        return dense_attention_with_sinks(q, k, v, sinks, scale)

    idx = _select_blocks(q, k, plan)  # [H, nbM, k_sel]
    cnt = plan.cnt_1d.unsqueeze(0).expand(H, -1).contiguous()  # [H, nbM]

    # Only K, V (2 heads, ~57 MB each) need 0..63 tail zero-padding for branchless interior loads; Q is zero-copy!
    k_pad = F.pad(k, (0, 0, 0, 0, 0, plan.padN)) if plan.padN else k
    v_pad = F.pad(v, (0, 0, 0, 0, 0, plan.padN)) if plan.padN else v

    out = torch.empty((S, H, D), dtype=q.dtype, device=q.device)
    _bsa_branchless_kernel[(plan.nbM, H)](
        q,
        k_pad,
        v_pad,
        sinks,
        out,
        idx,
        cnt,
        q.stride(0),
        q.stride(1),
        k_pad.stride(0),
        k_pad.stride(1),
        v_pad.stride(0),
        v_pad.stride(1),
        out.stride(0),
        out.stride(1),
        idx.stride(0),
        idx.stride(1),
        cnt.stride(0),
        S,
        H // G,
        D,
        BM,
        BN,
        scale * LOG2E,
        LN2,
        num_warps=8,
        num_stages=2,
    )
    del idx, cnt, k_pad, v_pad

    # Exact 100% DENSE FlashAttention for every Audio + Text query row!
    if plan.at_end > plan.at_start:
        q_at = q[plan.at_start : plan.at_end].contiguous()
        out[plan.at_start : plan.at_end] = dense_attention_with_sinks(
            q_at, k, v, sinks, scale
        )

    return out
