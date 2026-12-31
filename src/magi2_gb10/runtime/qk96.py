"""MAGI-specific 64Q/8KV layout. Fused FP32 RMS + 96d RoPE and Ulysses packing."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(A, QW, KW, R, INV, Y, EndV, EndA, MM: tl.constexpr, N: tl.constexpr, PEER: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    src = tl.load(INV + t)
    # q0:16 k0:2 v0:2 contiguous per peer.
    p = tl.where(h < 64, h // 16 * 20 + h % 16, 16 + (h % 8) // 2 * 20 + h % 2 + (h // 8 - 8) * 2)
    inp = A + (src * 80 + h) * 128
    if PEER:
        dest = Y + (((p // 20) * N + t) * 20 + p % 20) * 128
    else:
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


def pack(att, raw, ctx, rope, *, peer: bool = False):
    if not (
        raw.is_contiguous()
        and raw.shape[1] == 10240
        and rope.shape == (len(raw), 96)
        and rope.is_contiguous()
        and ctx.inv_perm.is_contiguous()
    ):
        raise ValueError("Invalid QK96 pack input layout")
    y = raw.new_empty((4, len(raw), 20, 128) if peer else (len(raw), 4, 20, 128))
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
        len(raw),
        peer,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _gate(X, G, P, Y, N: tl.constexpr, PEER: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    j = tl.arange(0, 128)
    src = tl.load(P + t)
    if PEER:
        offset = ((h // 16 * N + src) * 16 + h % 16) * 128
    else:
        offset = (src * 64 + h) * 128
    x = tl.load(X + offset + j).to(tl.float32)
    tl.store(Y + (t * 64 + h) * 128 + j, x * tl.load(G + t * 64 + h))


def gate(x, g, ctx, *, peer: bool = False):
    if not (x.is_contiguous() and g.is_contiguous()):
        raise ValueError("QK96 gate inputs must be contiguous")
    n = len(g)
    if x.shape != ((4, n, 16, 128) if peer else (n, 64, 128)) or g.shape != (n, 64):
        raise ValueError("Unexpected QK96 return layout")
    y = x.new_empty((n, 64, 128))
    _gate[(n, 64)](x, g, ctx.perm, y, n, peer, num_warps=1)
    return y
