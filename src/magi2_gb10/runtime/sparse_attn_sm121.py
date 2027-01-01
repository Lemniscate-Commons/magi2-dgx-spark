# SPDX-License-Identifier: Apache-2.0
"""Shared per-head multimodal selector, BF16 fallback, and optional C1 / Sage execution.

Audio and text query rows always use exact BF16 attention. Video and reference
rows can still influence audio and text in subsequent layers.
"""

from __future__ import annotations

import math
from magi2_gb10.runtime.mask_layout import BM, BN, MaskLayout, SparseConfig
from itertools import pairwise
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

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


class SparsePlan(MaskLayout):
    """Upload the packed, independently CPU-testable policy once per sequence."""

    def __init__(self, *, device, **geometry):
        super().__init__(**geometry)
        buf = self.packed()
        storage = torch.frombuffer(buf, dtype=torch.uint8).view(self.nbM, -1).to(device)
        lanes = torch.arange(8, device=device, dtype=torch.uint8)
        bits = (storage[:, :, None] >> lanes) & 1
        self.mandatory_mask = bits.flatten(1)[:, : self.nbN].bool().contiguous()
        self.ref_col_indices = torch.arange(
            self.nbN - self.ref_count, self.nbN, device=device, dtype=torch.long
        )
        self.ref_floor = torch.tensor(self.floors, device=device, dtype=torch.long)
        self.cnt_1d = torch.full((self.nbM,), self.k_sel, device=device, dtype=torch.int32)
        self.cnt_1d[self.at_m_lo : self.at_m_hi] = 0
        self.step = self.layer_index = 0
        self.calls = []
        self.bounded_calls = []
        self.audit_selection = False
        self.device_bounds = []
        self.padded_output = False
        self.fused_rotation = False
        self.measured_selection = None

    def kind(self):
        return self.cfg.route(self.step, self.layer_index, self.is_sparse_step())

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
    old_rows = 0
    if plan.video_dynamic and plan.ref_col_indices.numel():
        old_rows = plan.video_m
        video = scores[:, :old_rows]
        for _, start, end, floor in plan.quota_groups:
            sub = video[:, :, start:end]
            selected = sub.topk(floor, dim=-1, sorted=False).indices
            sub.scatter_(2, selected, math.inf)
        refs = video.index_select(2, plan.ref_col_indices)
        refs.masked_fill_(refs.isposinf(), -math.inf)
        n = min(refs.shape[-1], plan.video_dynamic)
        dyn = refs.topk(n, dim=-1, sorted=False).indices
        video.scatter_(2, plan.ref_col_indices[dyn], math.inf)
        del dyn, refs, video
    if plan.ref_quota > 0 and old_rows < plan.nbM:
        legacy = scores[:, old_rows:]
        ref_cols = plan.ref_col_indices
        ref_scores = legacy.index_select(2, ref_cols)  # [H, nbM, N_ref]
        top_ref_local = ref_scores.topk(plan.ref_quota, dim=-1, sorted=False).indices
        top_ref_global = ref_cols[top_ref_local]
        legacy.scatter_(2, top_ref_global, math.inf)
        del ref_scores, top_ref_local, top_ref_global

    idx = scores.topk(plan.k_sel, dim=-1, sorted=False).indices.to(torch.int32).contiguous()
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

    kind = "dense_bf16" if plan is None else plan.kind()
    if plan is not None:
        plan.calls.append((plan.layer_index, kind))
    padded = plan is not None and getattr(plan, "padded_output", False)
    if kind == "dense_bf16":
        if padded and S % 4:
            from magi2_gb10.runtime.rotation12 import dense_bf_padded

            return dense_bf_padded(q, k, v, sinks, scale)
        return dense_attention_with_sinks(q, k, v, sinks, scale)
    if kind == "dense_sage":
        from magi2_gb10.runtime.attn_v11 import dense_sage

        if getattr(plan, "fused_rotation", False):
            from magi2_gb10.runtime.rotation12 import dense

            if (
                H != 16
                or G != 2
                or scale != 128**-0.5
                or any(t.stride(1) != D or t.stride(0) * S + t.storage_offset() >= 2**30 for t in (q, k, v))
            ):
                raise ValueError("Unsupported fused GQA view")
            return dense(q, k, v, sinks, plan.at_start, plan.at_end, padded=padded)
        return dense_sage(q, k, v, sinks, plan, scale)
    idx = _select_blocks(q, k, plan)
    if plan.audit_selection and plan.layer_index == 2 and plan.measured_selection is None:
        from magi2_gb10.runtime.reference_audit import verify
        import time

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = verify(plan, idx)
        torch.cuda.synchronize()
        plan.measured_selection = dict(
            step=plan.step,
            layer=plan.layer_index,
            sec=time.perf_counter() - t0,
            **result,
        )
    if kind == "sparse_a":
        from magi2_gb10.runtime.path_a import path_a

        return path_a(q, k, v, sinks, plan, scale, idx, padded=padded)
    if kind != "sparse_bf16":
        from magi2_gb10.runtime.quant_sparse import quant_sparse

        return quant_sparse(q, k, v, sinks, plan, scale, idx)
    return bf16_bsa(q, k, v, sinks, plan, scale, idx)


def bf16_bsa(q, k, v, sinks, plan, scale, idx):
    S, H, D = q.shape
    G = k.shape[1]
    if not (idx.shape == (H, plan.nbM, plan.k_sel)):
        raise ValueError('sparse_attn_sm121: idx.shape == (H, plan.nbM, plan.k_sel)')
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
        out[plan.at_start : plan.at_end] = dense_attention_with_sinks(q_at, k, v, sinks, scale)

    return out
