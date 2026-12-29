"""MAGI-specific 64Q/8KV layout. Fused FP32 RMS + 96d RoPE and Ulysses packing."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(A, QW, KW, R, INV, Y, EndV, EndA, MM: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    src = tl.load(INV + t)
    # q0:16 k0:2 v0:2 contiguous per peer.
    p = tl.where(h < 64, h // 16 * 20 + h % 16, 16 + (h % 8) // 2 * 20 + h % 2 + (h // 8 - 8) * 2)
    inp = A + (src * 80 + h) * 128
    dest = Y + (t * 80 + p) * 128
    j = tl.arange(0, 128)
    a = tl.load(inp + j).to(tl.float32)
    if h < 72:
        m = 0
        if MM:
            m = (src >= EndV).to(tl.int32) + (src >= EndA).to(tl.int32)
        weight = tl.where(h < 64, QW, KW) + 128 * m
        inv = tl.rsqrt(tl.sum(a * a, axis=0) * (1.0 / 128.0) + 1.0e-6)
        a = (a * inv) * tl.load(weight + j)
        other = tl.where(j < 48, j + 48, j - 48)
        b = (tl.load(inp + other).to(tl.float32) * inv) * tl.load(weight + other)
        sin = tl.load(R + t * 96 + j % 48)
        cos = tl.load(R + t * 96 + 48 + j % 48)
        a = tl.where(j < 96, a * cos + tl.where(j < 48, -b, b) * sin, a)
    tl.store(dest + j, a)


def pack(att, raw, ctx, rope):
    assert raw.is_contiguous() and raw.shape[1] == 10240 and rope.shape == (len(raw), 96)
    assert rope.is_contiguous() and ctx.inv_perm.is_contiguous()
    y = raw.new_empty((len(raw), 4, 20, 128))
    _pack[(len(raw), 80)](
        raw,
        att.q_norm.weight,
        att.k_norm.weight,
        rope,
        ctx.inv_perm,
        y,
        ctx.sizes[0],
        sum(ctx.sizes[:2]),
        att.q_norm.num_modality == 3,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _gate(X, G, P, Y):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    j = tl.arange(0, 128)
    src = tl.load(P + t)
    x = tl.load(X + (src * 64 + h) * 128 + j).to(tl.float32)
    tl.store(Y + (t * 64 + h) * 128 + j, x * tl.load(G + t * 64 + h))


def gate(x, g, ctx):
    assert x.is_contiguous() and g.is_contiguous()
    y = torch.empty_like(x)
    _gate[(len(x), 64)](x, g, ctx.perm, y, num_warps=1)
    return y
