# SPDX-License-Identifier: Apache-2.0
"""Protected MAGI sparse attention. K is centred per 64-key block, not globally.
Every block gets its own Q·mean offset *before* merging softmax statistics.
All selectors and the complete Audio/Text dispatch are shared with the BF16 path.
"""

import math
import torch
import triton
import triton.language as tl
from magi2_gb10.runtime.sparse_attn_sm121 import BM, BN, dense_attention_with_sinks


@triton.jit
def _quant_q(X, Q, Scale, N, SX: tl.constexpr, NB: tl.constexpr):
    m, h = tl.program_id(0), tl.program_id(1)
    i = m * 128 + tl.arange(0, 128)
    d = tl.arange(0, 128)
    x = tl.load(X + i[:, None] * SX + h * 128 + d[None, :], i[:, None] < N, 0.0).to(tl.float32)
    a = tl.maximum(tl.max(tl.abs(x)), 1.0e-12) * (1.0 / 127.0)
    vals = tl.maximum(-127.0, tl.minimum(127.0, tl.extra.cuda.libdevice.rint(x / a)))
    tl.store(
        Q + ((h * NB + m) * 128 + tl.arange(0, 128)[:, None]) * 128 + d[None, :],
        vals.to(tl.int8),
    )
    tl.store(Scale + h * NB + m, a)


@triton.jit
def _quant_kv(
    K,
    V,
    KQ,
    KM,
    KS,
    VP,
    N,
    SK: tl.constexpr,
    SV: tl.constexpr,
    NB: tl.constexpr,
):
    b, g = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, 64)
    i = b * 64 + lane
    d = tl.arange(0, 128)
    k = tl.load(K + i[:, None] * SK + g * 128 + d[None, :], i[:, None] < N, 0.0).to(tl.float32)
    mean = tl.sum(k, axis=0) / tl.minimum(N - b * 64, 64).to(tl.float32)
    k = tl.where(i[:, None] < N, k - mean[None, :], 0.0)
    scale = tl.maximum(tl.max(tl.abs(k)), 1.0e-12) * (1.0 / 127.0)
    kq = tl.maximum(-127.0, tl.minimum(127.0, tl.extra.cuda.libdevice.rint(k / scale)))
    group = g * NB + b
    ptr = group * 8192 + lane[:, None] * 128 + d[None, :]
    tl.store(KQ + ptr, kq.to(tl.int8))
    tl.store(KM + group * 128 + d, mean.to(tl.float16))
    tl.store(KS + group, scale)
    v = tl.load(V + i[:, None] * SV + g * 128 + d[None, :], i[:, None] < N, 0.0)
    tl.store(VP + ptr, v)


@triton.jit
def _bias_tiles(
    Q,
    KM,
    IDX,
    Bias,
    N,
    HEAD0,
    SQ: tl.constexpr,
    NM: tl.constexpr,
    NK: tl.constexpr,
    SEL: tl.constexpr,
    MULT: tl.constexpr,
    BQ: tl.constexpr,
    BC: tl.constexpr,
):
    group, x, hh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head = HEAD0 + hh
    row = group // (128 // BQ)
    m = group * BQ + tl.arange(0, BQ)
    col = x * BC + tl.arange(0, BC)
    d = tl.arange(0, 128)
    ids = tl.load(IDX + (head * NM + row) * SEL + col, col < SEL, 0)
    q = tl.load(Q + m[:, None] * SQ + head * 128 + d[None, :], m[:, None] < N, 0.0).to(tl.float16)
    mu = tl.load(KM + ((head // 8) * NK + ids[:, None]) * 128 + d[None, :])
    delta = tl.dot(q, tl.trans(mu)) * MULT
    off = (
        ((hh * NM + row) * SEL + col[:, None]) * 128 + (group % (128 // BQ)) * BQ + tl.arange(0, BQ)[None, :]
    )
    tl.store(Bias + off, tl.trans(delta).to(tl.float16), col[:, None] < SEL)


@triton.jit
def _quant_bsa(
    Q,
    K,
    V,
    QS,
    KS,
    Bias,
    Sinks,
    Idx,
    Cnt,
    Y,
    N,
    BASE,
    NM: tl.constexpr,
    NK: tl.constexpr,
    SEL: tl.constexpr,
    MULT: tl.constexpr,
    M: tl.constexpr,
    BOUNDED: tl.constexpr,
):
    sub, hh = tl.program_id(0), tl.program_id(1)
    h = BASE + hh
    row = sub // (128 // M)
    count = tl.load(Cnt + row)
    if count == 0:
        return
    g = h // 8
    dy = tl.arange(0, 128)
    r = sub * M + tl.arange(0, M)
    q = tl.load(Q + (h * (NM * 128) + r[:, None]) * 128 + dy[None, :])
    qscale = tl.load(QS + h * NM + row) * MULT
    val = tl.zeros((M, 128), tl.float32)
    mass = tl.zeros((M,), tl.float32)
    peak = tl.full((M,), -float("inf"), tl.float32)
    block_ids = Idx + (h * NM + row) * SEL
    deltas = Bias + (hh * NM + row) * SEL * 128 + (sub % (128 // M)) * M + tl.arange(0, M)
    lanes = tl.arange(0, 64)
    size = SEL if BOUNDED else count
    for j in range(0, size):
        b = tl.load(block_ids + j)
        loc = g * NK + b
        keys = tl.load(K + loc * 8192 + lanes[:, None] * 128 + dy[None, :])
        ds = tl.load(KS + loc) * qscale
        delta = tl.load(deltas + j * 128).to(tl.float32)
        raw = tl.dot(q, tl.trans(keys), out_dtype=tl.int32)
        logits = raw.to(tl.float32) * ds + delta[:, None]
        logits = tl.where(b * 64 + lanes[None, :] < N, logits, -float("inf"))
        if BOUNDED:
            # A preflight bound guarantees that the exponentials, row sums
            # and FP32 dot accumulations fit without repeated recentering.
            p = tl.math.exp2(logits)
            mass = mass + tl.sum(p, axis=1)
        else:
            newpeak = tl.maximum(peak, tl.max(logits, axis=1))
            p = tl.math.exp2(logits - newpeak[:, None])
            keep = tl.math.exp2(peak - newpeak)
            mass = mass * keep + tl.sum(p, axis=1)
            val = val * keep[:, None]
            peak = newpeak
        v = tl.load(V + loc * 8192 + lanes[:, None] * 128 + dy[None, :])
        val = tl.dot(p.to(tl.bfloat16), v, val)
    if BOUNDED:
        lse = tl.math.log2(mass) * 0.6931471805599453
    else:
        lse = (peak + tl.math.log2(mass)) * 0.6931471805599453
    sink = tl.load(Sinks + h)
    result = val * (tl.sigmoid(lse - sink) / mass)[:, None]
    tl.store(
        Y + (r[:, None] * 16 + h) * 128 + dy[None, :],
        result.to(tl.bfloat16),
        r[:, None] < N,
    )


def pack(q, k, v, plan):
    n, h, d = q.shape
    nb, nk = plan.nbM, plan.nbN
    dev = q.device
    if (
        (n, h, d) != (plan.valid, 16, 128)
        or k.shape != v.shape
        or k.shape != (n, 2, d)
        or (BM, BN) != (128, 64)
    ):
        raise ValueError("Expected SM121 MAGI tile and head geometry")
    if any(t.stride(-1) != 1 or t.stride(1) != 128 or t.stride(0) <= 0 for t in (q, k, v)):
        raise ValueError("Invalid QKV strides")
    if max(t.storage_offset() + len(t) * t.stride(0) for t in (q, k, v)) >= 2**30:
        raise OverflowError("QKV layout")
    qq = torch.empty((16, nb, 128, 128), device=dev, dtype=torch.int8)
    qs = torch.empty((16, nb), device=dev, dtype=torch.float32)
    kk = torch.empty((2, nk, 64, 128), device=dev, dtype=torch.int8)
    km = torch.empty((2, nk, 128), device=dev, dtype=torch.float16)
    ks = torch.empty((2, nk), device=dev, dtype=torch.float32)
    vp = torch.empty((2, nk, 64, 128), device=dev, dtype=v.dtype)
    _quant_q[(nb, h)](q, qq, qs, n, q.stride(0), nb, num_warps=8)
    _quant_kv[(nk, 2)](k, v, kk, km, ks, vp, n, k.stride(0), v.stride(0), nk, num_warps=4)
    return qq, kk, vp, qs, ks, km


def quant_sparse(q, k, v, sinks, plan, scale, idx):
    if idx.dtype != torch.int32 or not idx.is_contiguous() or scale != 128**-0.5:
        raise ValueError("Expected contiguous int32 selectors and the MAGI attention scale")
    n = len(q)
    nm, nk, sel = plan.nbM, plan.nbN, plan.k_sel
    mult = scale * math.log2(math.e)
    if idx.shape != (16, nm, sel):
        raise ValueError("Invalid block selection shape")
    qq, kk, vp, qs, ks, km = pack(q, k, v, plan)
    # A centred key differs from a raw key by at most 2*||K||max in L2.
    # Include both quantization errors and margin for mean rounding.
    nq = torch.linalg.vector_norm(q, dim=-1, dtype=torch.float32).amax()
    nkv = torch.linalg.vector_norm(k, dim=-1, dtype=torch.float32).amax()
    qe = qs.amax() * 5.657
    ke = ks.amax() * 5.657
    limit = (nq + 2 * qe) * (nkv + ke) * mult * 1.005 + 0.01
    bound, maxv = torch.stack([limit, v.abs().amax().float()]).tolist()
    # 2^76 * 2^18 valid keys * 2^16 maximum V < 2^111.
    if not math.isfinite(bound) or not math.isfinite(maxv):
        raise FloatingPointError("Nonfinite attention bound")
    bounded = bound <= 76.0 and maxv <= 65504 and n <= 2**18
    if hasattr(plan, "bounded_calls"):
        plan.bounded_calls.append((bounded, bound))
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    # Use bounded head slices; no global [S,H,nbN] matrix or >31-bit element offsets.
    part = 4
    while part and part * nm * sel * 128 * 2 >= 2**31:
        part //= 2
    if part < 1:
        raise OverflowError("bias scratch")
    bias = torch.empty((part, nm, sel, 128), device=q.device, dtype=torch.float16)
    for start in range(0, 16, part):
        _bias_tiles[(nm, triton.cdiv(sel, 64), part)](
            q,
            km,
            idx,
            bias,
            n,
            start,
            q.stride(0),
            nm,
            nk,
            sel,
            mult,
            128,
            64,
            num_stages=2,
            num_warps=4,
        )
        _quant_bsa[(nm, part)](
            qq,
            kk,
            vp,
            qs,
            ks,
            bias,
            sinks,
            idx,
            plan.cnt_1d,
            out,
            n,
            start,
            nm,
            nk,
            sel,
            mult,
            128,
            bounded,
            num_warps=8,
            num_stages=4,
        )
    del bias, qq, kk, vp, qs, ks, km
    lo, hi = plan.at_start, plan.at_end
    if hi > lo:
        out[lo:hi] = dense_attention_with_sinks(q[lo:hi].contiguous(), k, v, sinks, scale)
    return out
