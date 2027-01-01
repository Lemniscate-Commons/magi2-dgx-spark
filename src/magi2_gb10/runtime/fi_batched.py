"""FlashInfer SM121 NVFP4 grouped inference. Padding and scale packing stay on device."""

import torch
import triton
import triton.language as tl
from magi2_gb10.runtime.p0_kernels import sw
from magi2_gb10.runtime.p0_route import _gather


@triton.jit
def _quant(X, Experts, Dest, Ptr, G, Q, S, K: tl.constexpr):
    i = tl.program_id(0)
    e = tl.load(Experts + i).to(tl.int32)
    d = tl.load(Dest + i).to(tl.int32)
    base = tl.load(Ptr + e)
    row = (base + 127 * e) // 128 * 128 + d - base
    j = tl.arange(0, K)
    x = tl.load(X + i * K + j).to(tl.float32)
    x = tl.reshape(x, (K // 16, 16))
    a = tl.max(tl.abs(x), axis=1)
    g = tl.load(G + e)
    s = tl.minimum(a / (6.0 * g), 448.0).to(tl.float8e4nv)
    k = tl.arange(0, K // 16)
    offset = (((row // 128) * (K // 64) + k // 4) * 32 + row % 32) * 16 + (row % 128) // 32 * 4 + k % 4
    tl.store(S + offset, s)
    scale = s.to(tl.float32) * g
    z = x * tl.where(scale > 0.0, 1.0 / scale, 0.0)[:, None]
    lo, hi = tl.split(tl.reshape(z, (K // 2, 2)))
    byte = tl.inline_asm_elementwise(
        "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $2, $1; mov.b32 $0, {v,0,0,0}; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    tl.store(Q + d * (K // 2) + tl.arange(0, K // 2), byte)


def mapping(ids, experts):
    counts = torch.zeros(experts, device=ids.device, dtype=torch.int32)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    pads = ((counts + 3) // 4 * 4).clamp_min_(4)
    ptr = torch.nn.functional.pad(pads.cumsum(0, dtype=torch.int32), (1, 0))
    dest = (
        torch.arange(len(ids), device=ids.device, dtype=torch.int32)
        + (ptr[:-1] - counts.cumsum(0, dtype=torch.int32) + counts)[ids]
    )
    return dest, ptr


def quant(x, ids, dest, ptr):
    n, k = x.shape
    e = len(ptr) - 1
    if not (x.is_contiguous() and k % 128 == 0):
        raise ValueError('fi_batched: x.is_contiguous() and k % 128 == 0')
    g = torch.zeros(e, dtype=torch.float32, device=x.device)
    g.scatter_reduce_(0, ids, x.abs().amax(1).float(), "amax")
    g.div_(2688).clamp_min_(1.0e-12)
    q = torch.zeros((n + 4 * e, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.zeros(
        (triton.cdiv(n + 4 * e, 128) * 128 + 128 * e, k // 16),
        device=x.device,
        dtype=torch.uint8,
    )
    _quant[(n,)](x, ids, dest, ptr, g, q, s.view(torch.float8_e4m3fn), k, num_warps=4)
    return q, s, g


def grouped(x, ids, dest, ptr, w, h):
    from flashinfer.gemm import group_gemm_nvfp4_nt_groupwise

    sl = slice(h * 256, (h + 1) * 256)
    q, s, g = quant(x, ids, dest, ptr)
    return group_gemm_nvfp4_nt_groupwise(
        q,
        w.nvfp4_weight[sl],
        s,
        w.nvfp4_scales[sl].view(torch.uint8),
        ptr,
        g * w.nvfp4_global_scale[sl],
        tile_m=128,
        tile_n=128,
        tile_k=128,
        swap_ab=True,
        out_dtype=torch.bfloat16,
    )


def routing(m, x):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    for base in range(0, len(x), 4096):
        block = x[base : base + 4096]
        probs, ids = m._route(block)
        for h in range(4):
            experts, order = ids[h].flatten().sort(stable=True)
            dest, ptr = mapping(experts, 256)
            inverse = torch.empty_like(order)
            inverse.scatter_(0, order, dest.long())
            rows = block[:, h].index_select(0, order // 8)
            gu = grouped(rows, experts, dest, ptr, m.W_gate_up, h)
            hid = sw(gu).index_select(0, dest)
            del gu
            y = grouped(hid, experts, dest, ptr, m.W_down, h)
            _gather[(len(block),)](y, inverse, probs[h], out[base:, h], 4)
            del rows, hid, y
    return out
