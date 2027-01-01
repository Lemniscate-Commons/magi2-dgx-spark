# SPDX-License-Identifier: Apache-2.0
"""ATen-ordered modality RMSNorm and a shared-input MXFP8 pair."""

import torch
import triton
import triton.language as tl
from magi2_gb10.runtime.precision import sm121_mxfp8_linear


@triton.jit
def _square(X, Y, B: tl.constexpr):
    off = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(X + off).to(tl.float32)
    tl.store(Y + off, a * a)


@triton.jit
def _weighted(X, W, INV, Y, V, VA, WIDTH: tl.constexpr, SHARED: tl.constexpr, B: tl.constexpr):
    off = tl.program_id(0) * B + tl.arange(0, B)
    row = tl.program_id(0) // (WIDTH // B)
    mode = 0 if SHARED else tl.where(row < V, 0, tl.where(row < VA, 1, 2))
    a = tl.load(X + off).to(tl.float32)
    wt = tl.load(W + mode * WIDTH + off % WIDTH)
    inv = tl.load(INV + row)
    tl.store(Y + off, (a * inv) * wt)


def modality_rms_norm(module, x, sizes, consume=False):
    rows, d = x.shape
    w = module.weight
    if not (
        x.dtype == torch.bfloat16
        and w.dtype == torch.float32
        and x.is_contiguous()
        and w.is_contiguous()
        and w.numel() in (d, 3 * d)
        and sum(sizes) == rows
        and len(sizes) == 3
        and rows * d < 2**31
        and (module.out_dtype or x.dtype) == x.dtype
        and d == 6144
    ):
        raise ValueError("Unexpected normalization inputs")
    y = x if consume else torch.empty_like(x)
    if rows:
        # Preserve ATen reduction order. No per-row weight expansion or host
        # tensors inside the reduction. Reuse the same small FP32 tile.
        scratch = torch.empty((min(rows, 8192), d), device=x.device, dtype=torch.float32)
        factors = torch.empty(rows, device=x.device, dtype=torch.float32)
        for start in range(0, rows, len(scratch)):
            n = min(len(scratch), rows - start)
            _square[(n * d // 1024,)](x[start:], scratch, 1024, num_warps=4)
            torch.mean(scratch[:n], dim=1, out=factors[start : start + n])
        factors.add_(module.eps).rsqrt_()
        _weighted[(rows * d // 1024,)](
            x,
            w,
            factors,
            y,
            sizes[0],
            sizes[0] + sizes[1],
            d,
            w.numel() == d,
            1024,
            num_warps=4,
        )
    return y


@triton.jit
def _paired_act(X, Y, N_ROWS, B: tl.constexpr, I: tl.constexpr):
    p = tl.program_id(0)
    row = p // (2 * I // B)
    pair = (p // (I // B)) % 2
    c = p % (I // B) * B + tl.arange(0, B)
    k = row * (4 * I) + pair * (2 * I) + c
    v = tl.minimum(tl.load(X + k).to(tl.float32), 7.0)
    u = tl.maximum(-7.0, tl.minimum(7.0, tl.load(X + k + I).to(tl.float32)))
    tl.store(Y + (pair * N_ROWS + row) * I + c, v * tl.sigmoid(1.702 * v) * (u + 1.0))


def paired_layers(m, x, mode, chunk=16384):
    if x.ndim != 2 or x.size(1) != 6144 or x.dtype != torch.bfloat16 or mode not in (0, 1, 2) or not len(x):
        raise ValueError("Bad modality run")
    shared = m.shared_gate_up_proj.weight
    spec = m.modality_gate_up_proj.weight

    # Scale rows of both branches use the same 128-row swizzle, without interleaving across matrices.
    def stack(key):
        left = getattr(shared, key)
        right = getattr(spec, key).chunk(3)[mode]
        if left.shape != right.shape or left.size(0) != 4096:
            raise ValueError("Incompatible stacked weights")
        if left.element_size() != 1 or left.dtype != right.dtype:
            raise ValueError(key)
        return torch.cat((left.view(torch.uint8), right.view(torch.uint8))).view(left.dtype)

    q = stack("mxfp8_weight")
    scales = stack("mxfp8_scales")
    for i in range(0, len(x), chunk):
        z = x[i : i + chunk]
        # The public linear path quantizes the shared input once, then applies both sets of columns.
        gu = sm121_mxfp8_linear(z, q, scales)
        if not (gu.is_contiguous() and gu.shape == (len(z), 8192)):
            raise ValueError('pointwise: gu.is_contiguous() and gu.shape == (len(z), 8192)')
        hid = z.new_empty((2, len(z), 2048))
        _paired_act[(len(z) * 8,)](gu, hid, len(z), 512, 2048, num_warps=4)
        del gu
        wd = m.modality_down_proj.weight
        a = m.shared_down_proj(hid[0])
        b = sm121_mxfp8_linear(hid[1], wd.mxfp8_weight.chunk(3)[mode], wd.mxfp8_scales.chunk(3)[mode])
        del hid
        yield slice(i, i + len(z)), a + b
        del a, b


def paired_add(m, z, sizes, result):
    lo = 0
    for mode, n in enumerate(sizes):
        if n:
            for sl, delta in paired_layers(m, z[lo : lo + n], mode):
                result[lo + sl.start : lo + sl.stop].add_(delta)
                del delta
        lo += n
    return result


def attention_inputs(m, x, ctx, chunk=2048):
    z = modality_rms_norm(m.pre_norm, x, ctx.sizes, getattr(ctx, "consume_scratch", False))
    gate = torch.empty((len(x), m.num_heads_q), dtype=torch.float32, device=x.device)
    weight = m.linear_g.weight.view(-1, m.num_heads_q, x.size(1))
    start = 0
    for h, n in enumerate(ctx.sizes):
        wt = weight[h if len(weight) > 1 else 0]
        for i in range(start, start + n, chunk):
            sl = slice(i, min(start + n, i + chunk))
            torch.mm(z[sl].float(), wt.T, out=gate[sl])
        start += n
    gate.sigmoid_()
    return z, gate
