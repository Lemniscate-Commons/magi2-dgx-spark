# SPDX-License-Identifier: Apache-2.0
"""One CTA per (Q tile, head). Global Smooth-K removes the selected-tile bias tensor."""

import math
import torch
import triton
import triton.language as tl
from magi2_gb10.runtime.rotation12 import matrix, output
from magi2_gb10.runtime.sparse_attn_sm121 import dense_attention_with_sinks


@triton.jit
def _prepare(
    X,
    KM,
    R,
    DST,
    SCALE,
    CORR,
    BOUND,
    V,
    PV,
    N,
    SX: tl.constexpr,
    SV: tl.constexpr,
    H: tl.constexpr,
    PAD: tl.constexpr,
    B: tl.constexpr,
    GROUP: tl.constexpr,
    Q: tl.constexpr,
    SM: tl.constexpr,
    ROTATE: tl.constexpr,
    GAIN,
    BALANCE: tl.constexpr,
    FIT: tl.constexpr,
    DIRECT: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    rows = b * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    raw = tl.load(X + rows[:, None] * SX + h * 128 + d[None, :], rows[:, None] < N, 0.0).to(tl.float32)
    if Q:
        mu = tl.load(KM + (h // 8) * 128 + d)
        add = tl.sum(raw * mu[None, :], 1) * SM
        tl.store(CORR + h * PAD + rows, add)
    else:
        mu = tl.load(KM + h * 128 + d)
        raw = tl.where(rows[:, None] < N, raw - mu[None, :], 0.0)
    if BALANCE:
        if Q:
            factor = tl.load(GAIN + (h // 8) * 128 + d)
            raw = raw * factor[None, :]
        else:
            factor = tl.load(GAIN + h * 128 + d)
            raw = raw / factor[None, :]
    if ROTATE:
        r = tl.load(R + d[:, None] * 128 + d[None, :])
        z = tl.dot(raw.to(tl.float16), r, out_dtype=tl.float32)
    else:
        z = raw
    peak = tl.max(tl.abs(z), axis=1)
    if GROUP == 1:
        step = tl.maximum(peak, 1.0e-12) * (1.0 / 127.0)
    else:
        maxima = tl.max(tl.reshape(peak, (B // GROUP, GROUP)), 1)
        step = tl.reshape(
            tl.broadcast_to(
                tl.maximum(maxima[:, None], 1.0e-12) * (1.0 / 127.0),
                (B // GROUP, GROUP),
            ),
            (B,),
        )
    a = tl.extra.cuda.libdevice.rint(z / step[:, None])
    qz = tl.maximum(-127.0, tl.minimum(127.0, a)).to(tl.int8)
    if FIT > 0:
        # Preserve the projection onto the selected integer direction. Amax sets
        # the code, not the final row multiplier. No additional payload or GEMM.
        direction = qz.to(tl.float32)
        energy = tl.maximum(1.0, tl.sum(direction * direction, 1))
        if FIT == 1:
            step = tl.sum(z * direction, 1) / energy
        elif FIT == 2:
            step = tl.sqrt(tl.sum(raw * raw, 1) / energy)
        else:
            step = (tl.sum(z * direction, 1) / energy) * 1.000106828
    offsets = (h * PAD + rows[:, None]) * 128 + d[None, :]
    tl.store(DST + offsets, qz)
    tl.store(SCALE + h * PAD + rows, step)
    # L2 bound on the actual quantized vectors, plus guard for the accumulator.
    bound = tl.max(tl.sqrt(tl.sum(qz.to(tl.float32) * qz.to(tl.float32), 1)) * step)
    slot = h * (PAD // B) + b
    if not Q:
        v = tl.load(V + rows[:, None] * SV + h * 128 + d[None, :], rows[:, None] < N, 0.0)
        if not DIRECT:
            tl.store(PV + offsets, v)
        bound = tl.where(tl.max(tl.abs(v.to(tl.float32))) <= 65504.0, bound, float("inf"))
    tl.store(BOUND + slot, bound)


@triton.jit
def _sparse(
    Q,
    K,
    V,
    QS,
    KS,
    Delta,
    Sinks,
    Idx,
    Y,
    N,
    NM: tl.constexpr,
    NK: tl.constexpr,
    SEL: tl.constexpr,
    MULT: tl.constexpr,
    M: tl.constexpr,
    SWZ: tl.constexpr,
    HEADS: tl.constexpr,
    KB: tl.constexpr,
    MODE: tl.constexpr,
    SV: tl.constexpr,
    ORDER: tl.constexpr,
    AT0: tl.constexpr,
    AT1: tl.constexpr,
):
    pid = tl.program_id(0)
    # Stripe CTAs across same-group Q heads and neighbouring query tiles.
    # The truncated last stripe is enumerated without a partial subgroup.
    T: tl.constexpr = NM * (128 // M)
    if ORDER == 0:
        h = pid // T
        sub = pid % T
    elif ORDER == 1:
        g0 = pid // (8 * T)
        within = pid % (8 * T)
        band = within // (SWZ * 8)
        span = tl.minimum(T - band * SWZ, SWZ)
        h = g0 * 8 + within % 8
        sub = band * SWZ + (within % (SWZ * 8)) // 8
    else:
        g0 = pid // (8 * T)
        within = pid % (8 * T)
        band = within // (SWZ * 8)
        span = tl.minimum(T - band * SWZ, SWZ)
        h = g0 * 8 + (within % (SWZ * 8)) // span
        sub = band * SWZ + within % span
    row = sub // (128 // M)
    if (row >= AT0) & (row < AT1):
        return
    g = h // 8
    lanes = tl.arange(0, 64)
    d = tl.arange(0, 128)
    r = sub * M + tl.arange(0, M)
    ii = h * (NM * 128) + r
    q = tl.load(Q + ii[:, None] * 128 + d[None, :])
    qs = tl.load(QS + ii) * MULT
    ptr = Idx + (h * NM + row) * SEL
    acc = tl.zeros((M, 128), tl.float32)
    mass = tl.zeros((M,), tl.float32)
    if MODE == 1:
        deferred = tl.zeros((M, 64), tl.float32)
    for j in range(0, SEL):
        blk = tl.load(ptr + j)
        addr = (g * NK + blk) * 8192 + lanes[:, None] * 128 + d[None, :]
        k = tl.load(K + addr)
        raw = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
        if KB == 64:
            ds = tl.load(KS + (g * NK + blk) * 64) * qs
            logits = raw.to(tl.float32) * ds[:, None]
        else:
            ks = tl.load(KS + (g * NK + blk) * 64 + lanes)
            logits = raw.to(tl.float32) * qs[:, None] * ks[None, :]
        logits = tl.where(blk * 64 + lanes[None, :] < N, logits, -float("inf"))
        p = tl.math.exp2(logits)
        if MODE == 1:
            deferred += p
        else:
            mass += tl.sum(p, axis=1)
        if SV > 0:
            keys = tl.minimum(blk * 64 + lanes, N - 1)
            v = tl.load(V + keys[:, None] * SV + g * 128 + d[None, :])
        else:
            v = tl.load(V + addr)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
    if MODE == 1:
        mass = tl.sum(deferred, 1)
    correction = tl.load(Delta + ii)
    logsum = tl.math.log2(mass) * 0.6931471805599453 + correction
    sink = tl.load(Sinks + h)
    result = acc * (tl.sigmoid(logsum - sink) / mass)[:, None]
    tl.store(
        Y + (r[:, None] * 16 + h) * 128 + d[None, :],
        result.to(tl.bfloat16),
        r[:, None] < N,
    )


def pack(q, k, v, plan, qgroup=32, kgroup=64, seed=1, direct=True, fit=0):
    n = len(q)
    dev = q.device
    if not (n == plan.valid and n <= 2**18 and q.shape == (n, 16, 128) and k.shape == v.shape == (n, 2, 128)):
        raise ValueError('path_a: n == plan.valid and n <= 2**18 and q.shape == (n, 16, 128) and k.shape == v.shape == (n, 2, 128)')
    if not (all(
        t.stride(1) == 128
        and t.stride(2) == 1
        and t.dtype == torch.bfloat16
        and t.stride(0) * n + t.storage_offset() < 2**30
        for t in (q, k, v)
    )):
        raise ValueError('path_a: all( t.stride(1) == 128 and t.stride(2) == 1 and t.dtype == torch.bfloat16 and t.stride(0) * n + t.storage_offset() < 2**30 for t in (q, k, v) )')
    qm, kn = plan.nbM * 128, plan.nbN * 64
    km = k.mean(0, dtype=torch.float32).contiguous()
    mix, sign = divmod(abs(seed), 100)
    rot = matrix(dev, sign)
    if mix:
        # Equalize paired dimensions without changing their exact inner product.
        # Subsample rows to estimate RMS. Statistics never leave the device.
        a = q[::61].float().reshape(-1, 2, 8, 128).square_().mean((0, 2))
        b = k[::61].float().sub_(km).square_().mean(0)
        power = {1: 0.25, 2: 0.125, 3: 0.1875, 4: 0.0625, 5: 0.3125}[mix]
        gain = (b.clamp_min_(1.0e-6) / a.clamp_min_(1.0e-6)).pow_(power).clamp_(0.25, 4.0)
    else:
        gain = km

    def empty(*shape, dtype=torch.float32):
        return torch.empty(shape, device=dev, dtype=dtype)

    iq = empty(16, qm, 128, dtype=torch.int8)
    ik = empty(2, kn, 128, dtype=torch.int8)
    pv = v if direct else empty(2, kn, 128, dtype=v.dtype)
    qs = empty(16, qm)
    ks = empty(2, kn)
    corr = empty(16, qm)
    qbound = empty(2, 8 * qm // 64)
    kbound = empty(2, kn // 64)
    for src, dest, sc, bnd, grp, pad, isq in (
        (q, iq, qs, qbound, qgroup, qm, True),
        (k, ik, ks, kbound, kgroup, kn, False),
    ):
        if not (grp in (1, 8, 16, 32, 64)):
            raise ValueError('path_a: grp in (1, 8, 16, 32, 64)')
        _prepare[(pad // 64, src.size(1))](
            src,
            km,
            rot,
            dest,
            sc,
            corr,
            bnd,
            v,
            pv,
            n,
            src.stride(0),
            v.stride(0),
            src.size(1),
            pad,
            64,
            grp,
            isq,
            128.0 ** (-0.5),
            seed >= 0,
            gain,
            bool(mix),
            (fit // 10 if isq else fit % 10),
            direct,
            num_warps=4,
            num_stages=1,
        )
    bound = qbound.amax(1) * kbound.amax(1) * ((128.0**-0.5) * math.log2(math.e) * 1.01)
    return iq, ik, pv, qs, ks, corr, bound


def path_a(
    q,
    k,
    v,
    sinks,
    plan,
    scale,
    idx,
    *,
    cfg=(128, 8, 4, 16, 1, 1, 1, 1, 0, True, 22),
    info=None,
    padded=False,
):
    m, nw, ns, swz, order, qg, kg, seed, mode, direct, *option = cfg
    fit = option[0] if option else 0
    if not (not fit % 10 or kg != 64):
        raise ValueError('path_a: not fit % 10 or kg != 64')
    n = len(q)
    nm = plan.nbM
    nk = plan.nbN
    sel = plan.k_sel
    if not (scale == 128**-0.5
        and idx.is_contiguous()
        and tuple(idx.shape) == (16, nm, sel)
        and idx.dtype == torch.int32):
        raise ValueError('path_a: scale == 128**-0.5 and idx.is_contiguous() and tuple(idx.shape) == (16, nm, sel) and idx.dtype == torch.int32')
    iq, ik, pv, qs, ks, delta, bound = pack(q, k, v, plan, qg, kg, seed, direct, fit)
    # Do not transfer any scalar to host in a layer. Reject an out-of-domain
    # step before the solver advances. margin: 2^76 * 2^18 * 2^16 < 2^111.
    if hasattr(plan, "device_bounds"):
        plan.device_bounds.append(bound)
    elif info is None:
        torch._assert_async((bound <= 76).all(), "Sparse logits beyond calibrated bound")
    out = output(q, padded)
    obj = _sparse[(nm * (128 // m) * 16,)](
        iq,
        ik,
        pv,
        qs,
        ks,
        delta,
        sinks,
        idx,
        out,
        n,
        nm,
        nk,
        sel,
        scale * math.log2(math.e),
        m,
        swz,
        16,
        kg,
        mode,
        (v.stride(0) if direct else 0),
        order,
        plan.at_m_lo,
        plan.at_m_hi,
        num_warps=nw,
        num_stages=ns,
    )
    del iq, ik, pv, qs, ks, delta
    if info is not None:
        info.update(
            bound=bound.tolist(),
            smem=obj.metadata.shared,
            registers=obj.n_regs,
            spills=obj.n_spills,
            bias_bytes=0,
            part=16,
            config=cfg,
        )
        if not (max(info["bound"]) <= 76):
            raise ValueError('path_a: max(info["bound"]) <= 76')
    lo, hi = plan.at_start, plan.at_end
    if hi > lo:
        out[lo:hi] = dense_attention_with_sinks(q[lo:hi].contiguous(), k, v, sinks, scale)
    return out
