"""Bounded 16-expert BF16 workspace. Group offsets and inverse permutations on GPU."""

import torch
import triton
import triton.language as tl
from functools import lru_cache
from magi2_gb10.runtime.unpack_sm121 import unpack
from magi2_gb10.runtime.p0_kernels import sw


@triton.jit
def _group(
    X,
    W,
    ENDS,
    Y,
    BLOCKS,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Each expert contributes ceil(rows/BM) blocks. Persistent CTAs walk
    # disjoint tiles. The 16-entry scan also covers absent experts.
    ex = tl.arange(0, 16)
    ends = tl.load(ENDS + ex)
    starts = tl.load(ENDS + ex - 1, ex > 0, 0)
    prefix = tl.cumsum(tl.cdiv(ends - starts, BM), 0)
    for tile in tl.range(tl.program_id(0), BLOCKS, tl.num_programs(0)):
        mb = tile // (N // BN)
        e = tl.sum((prefix <= mb).to(tl.int32), 0)
        if e < 16:
            prev = tl.sum(tl.where(ex == e - 1, prefix, 0), 0)
            lo = tl.load(ENDS + e - 1, e > 0, 0)
            hi = tl.load(ENDS + e)
            m = lo + (mb - prev) * BM + tl.arange(0, BM)
            n = tile % (N // BN) * BN + tl.arange(0, BN)
            acc = tl.zeros((BM, BN), tl.float32)
            for i in range(K // BK):
                k = i * BK + tl.arange(0, BK)
                a = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < hi, 0.0)
                b = tl.load(W + e * N * K + n[:, None] * K + k[None, :])
                acc = tl.dot(a, tl.trans(b), acc)
            tl.store(Y + m[:, None] * N + n[None, :], acc, m[:, None] < hi)


def mm(x, w, ends, out, kind):
    if kind == "torch":
        return torch.nn.functional.grouped_mm(x, w.transpose(1, 2), offs=ends)
    _, n, k = w.shape
    blocks = (triton.cdiv(len(x), 128) + 15) * (n // 128)
    _group[(min(blocks, 192),)](x, w, ends, out, blocks, n, k, 128, 128, 64, num_warps=4, num_stages=3)
    return out


@triton.jit
def _gather(Y, INV, PROB, OUT, HEADS: tl.constexpr):
    t = tl.program_id(0)
    j = tl.arange(0, 512)
    z = tl.zeros((512,), tl.float32)
    for i in tl.static_range(8):
        r = tl.load(INV + t * 8 + i).to(tl.int64)
        z += tl.load(Y + r * 512 + j).to(tl.float32) * tl.load(PROB + t * 8 + i)
    tl.store(OUT + t * HEADS * 512 + j, z)


@lru_cache(maxsize=1)
def workspace(device):
    # gate_up and down are never live together. 64+256+128+32+32 MiB.
    def buf(*size):
        return torch.empty(size, device=device, dtype=torch.bfloat16)

    return (
        buf(16, 4096, 512),
        buf(32768, 4096),
        buf(32768, 2048),
        buf(32768, 512),
        buf(32768, 512),
    )


def weight(mod, start, lut, out):
    sl = slice(start, start + 16)
    q = mod.nvfp4_weight[sl]
    buf = out.flatten()[: q.numel() * 2].view(16, q.size(1), -1)
    return unpack(q, mod.nvfp4_scales[sl], mod.nvfp4_global_scale[sl], lut, buf)


def routing(m, x, lut, kind="torch", max_routes=32768):
    S, H, D = x.shape
    if not (H == 4 and D == 512 and m.top_k == 8 and m.num_experts == 256):
        raise ValueError('p0_route: H == 4 and D == 512 and m.top_k == 8 and m.num_experts == 256')
    scratch, gu, hid, rows, down = workspace(x.device)
    result = torch.empty_like(x, memory_format=torch.contiguous_format)
    for base in range(0, S, 65536):
        block = x[base : base + 65536]
        probs, ids = m._route(block)
        order = ids.view(H, -1).argsort(dim=1, stable=True)
        inverse = torch.empty_like(order)
        inverse.scatter_(1, order, torch.arange(order.shape[1], device=x.device).expand_as(order))
        counts = torch.zeros((H, 256), device=x.device, dtype=torch.int32)
        flat = ids.view(H, -1)
        counts.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.int32))
        ends = counts.cumsum(1, dtype=torch.int32)
        # One compact transfer per block for variable-size launch bounds only.
        bounds = ends[:, 15::16].tolist()
        y = x.new_empty(len(block) * 8, D)
        for h in range(H):
            lo = 0
            for group, hi in enumerate(bounds[h]):
                idx = h * 256 + group * 16
                for a in range(lo, hi, max_routes):
                    b = min(hi, a + max_routes)
                    n = b - a
                    offsets = (ends[h, group * 16 : group * 16 + 16] - a).clamp_(0, n)
                    torch.index_select(block[:, h], 0, order[h, a:b] // 8, out=rows[:n])
                    w = weight(m.W_gate_up, idx, lut, scratch)
                    z = mm(rows[:n], w, offsets, gu[:n], kind)
                    sw(z, hid[:n])
                    del z
                    w = weight(m.W_down, idx, lut, scratch)
                    if kind == "torch":
                        y[a:b].copy_(mm(hid[:n], w, offsets, down[:n], kind))
                    else:
                        mm(hid[:n], w, offsets, y[a:b], kind)
                lo = hi
            _gather[(len(block),)](y, inverse[h], probs[h], result[base:, h], H)
        del y
    return result
