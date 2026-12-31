# SPDX-License-Identifier: Apache-2.0
"""Async BF16 Local-Q dense attention for MAGI-2 (64Q/8KV) on four GB10 ranks.

Each rank keeps its local 64 query heads sequence-sharded and gathers only the
8 KV heads across ranks asynchronously while overlapping gate projection and
query RMSNorm + 96D RoPE packing.
"""

import torch as t
import torch.distributed as dist
import triton
import triton.language as tl

from magi2_gb10.runtime import qk96
from magi2_gb10.runtime import rotation12 as rot
from magi2_gb10.runtime.pointwise import modality_rms_norm


@triton.jit
def _split_norm_rope(X, W, R, INV, Y, EndV, EndA, MM: tl.constexpr, KV: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    src = tl.load(INV + pos)
    if KV:
        h = j + 64
        out_pos = (pos * 16 + j) * 128
    else:
        h = j
        out_pos = (pos * 64 + j) * 128
    address = X + (src * 80 + h) * 128
    lane = tl.arange(0, 128)
    v = tl.load(address + lane).to(tl.float32)
    if h < 72:
        m = 0
        if MM:
            m = (src >= EndV).to(tl.int32) + (src >= EndA).to(tl.int32)
        w = W + m * 128
        p = tl.rsqrt(tl.sum(v * v, axis=0) * (1.0 / 128.0) + 1.0e-6)
        v = (v * p) * tl.load(w + lane)
        phase = tl.where(lane < 48, lane + 48, lane - 48)
        z = (tl.load(address + phase).to(tl.float32) * p) * tl.load(w + phase)
        sn = tl.load(R + pos * 96 + lane % 48)
        cs = tl.load(R + pos * 96 + 48 + lane % 48)
        v = tl.where(lane < 96, v * cs + tl.where(lane < 48, -z, z) * sn, v)
    tl.store(Y + out_pos + lane, v)


def pack_part(att, raw, ctx, rope, kv: bool):
    n = len(raw)
    if not (
        raw.is_contiguous()
        and raw.shape == (n, 10240)
        and rope.shape == (n, 96)
        and rope.is_contiguous()
        and ctx.inv_perm.is_contiguous()
    ):
        raise ValueError("Invalid QKV / RoPE layout for BF16 Local-Q packing")
    out = raw.new_empty((n, 2, 8, 128) if kv else (n, 64, 128))
    norm = att.k_norm if kv else att.q_norm
    _split_norm_rope[(n, 16 if kv else 64)](
        raw,
        norm.weight,
        rope,
        ctx.inv_perm,
        out,
        ctx.sizes[0],
        sum(ctx.sizes[:2]),
        norm.num_modality == 3,
        kv,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


def compute_gates(att, x, sizes):
    """Exact FP32 chunked gate projection overlapped with async KV gather."""
    g = t.empty((len(x), 64), device=x.device, dtype=t.float32)
    weights = att.linear_g.weight.view(-1, 64, x.size(1))
    top = 0
    for m_id, length in enumerate(sizes):
        w = weights[m_id if len(weights) > 1 else 0]
        for row in range(top, top + length, 2048):
            end = min(top + length, row + 2048)
            t.mm(x[row:end].float(), w.T, out=g[row:end])
        top += length
    return g.sigmoid_()


def issue_kv_gather(data, send):
    return dist.all_gather_into_tensor(data, send, async_op=True)


def wait_kv_gather(work):
    work.wait()


def flash_with_sinks_local(q, k_full, v_full, sinks, valid: int, *, q_start: int):
    rows = len(q)
    if not (
        q.shape[1:] == (64, 128)
        and k_full.shape == v_full.shape
        and k_full.shape[1:] == (8, 128)
        and len(k_full) >= valid
        and sinks.numel() == 64
        and dist.get_world_size() == 4
        and q_start == dist.get_rank() * rows
    ):
        raise ValueError("Invalid tensor geometry or rank alignment for BF16 Local-Q attention")
    n = max(0, min(rows, valid - q_start))
    if n <= 0:
        return q.new_zeros((rows, 64, 128))
    q_live, k_live, v_live = q[:n], k_full[:valid], v_full[:valid]
    y, lse, *_ = t.ops.aten._flash_attention_forward.default(
        q_live[None],
        k_live[None],
        v_live[None],
        None,
        None,
        n,
        len(k_live),
        0.0,
        False,
        False,
        scale=128.0**-0.5,
    )
    if not (y.is_contiguous() and lse.stride(-1) == 1):
        raise RuntimeError("Unexpected FlashAttention output or LSE stride")
    out = q.new_empty((rows, 64, 128))
    rot._post[(triton.cdiv(n, 16), 64)](y, lse, sinks, out, n, lse.stride(1), 64, 16, num_warps=4)
    if rows > n:
        out[n:].zero_()
    return out


def local_bf16_attention(att, x, rope, ctx):
    rows = len(x)
    if (att.num_heads_q, att.num_heads_kv, att.head_dim) != (64, 8, 128):
        raise ValueError("BF16 Local-Q attention requires MAGI-2 64Q/8KV head_dim=128")
    plan = getattr(ctx, "sparse_plan", None)
    if plan is not None:
        plan.layer_index = att.layer_index
        plan.calls.append((att.layer_index, "dense_bf16"))
    z = modality_rms_norm(att.pre_norm, x, ctx.sizes, getattr(ctx, "consume_scratch", False))
    raw = att.linear_qkv(z, ctx.sizes)
    send = pack_part(att, raw, ctx, rope, True)
    data = send.new_empty((rows * 4, 2, 8, 128))
    work = issue_kv_gather(data, send)
    try:
        gate = compute_gates(att, z, ctx.sizes)
        q = pack_part(att, raw, ctx, rope, False)
    finally:
        wait_kv_gather(work)
    del send, raw, z
    y = flash_with_sinks_local(
        q,
        data[:, 0],
        data[:, 1],
        att.sinks,
        ctx.valid,
        q_start=dist.get_rank() * rows,
    )
    del q, data
    return att.linear_proj(qk96.gate(y, gate, ctx, peer=False).flatten(1), ctx.sizes)
