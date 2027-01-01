# SPDX-License-Identifier: Apache-2.0
"""Protected SM121 native INT8 routed MoE kernels (GU row/ch + Down K64 absmax).

Requantizes NVFP4 expert weights on the fly into explicit 8-bit integer codes with
separate FP32 dequantization scales so Triton lowers the inner dot products to native
SM121 IMMA.16832.S8.S8.SAT instructions while preserving SwiGLU7 clamping in FP32.
"""

from __future__ import annotations

import torch as t
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from magi2_gb10.runtime import p0_route_fused as ref
from magi2_gb10.runtime.job_spec import MAX_INT8_MOE_TOKENS, validate_int8_moe_tokens, validate_recipe
from magi2_gb10.runtime.p0_route import _gather
from magi2_gb10.runtime.router_ieee import finish, fma

DEFAULT_RECIPE = ("irow", "irow", "i64", "i64")
DEFAULT_CONFIG = (128, 64, 2, 2)
MAP = {"bf": 0, "frow": 1, "mx32": 2, "flat": 3, "fixed8": 4, "irow": 5, "i64": 6, "ls64": 7}


def use_int8_step(step: int, total_steps: int) -> bool:
    """Protect steps 0, 1 and the final step in W4A16; run INT8 on interior steps."""
    return total_steps > 3 and 2 <= step <= total_steps - 2


@triton.jit
def _quant(A, Out, S, Global, B: tl.constexpr, ROWS: tl.constexpr, MODE: tl.constexpr, PER_E: tl.constexpr):
    pid = tl.program_id(0)
    ix = pid * (ROWS * B) + tl.arange(0, ROWS * B)
    b = pid * ROWS + tl.arange(0, ROWS)
    z = tl.load(A + ix).to(tl.float32).reshape((ROWS, B))
    peak = tl.max(tl.abs(z), 1)
    if MODE == 0:
        scale = tl.full((ROWS,), 1.0, tl.float32)
        codes = z
    elif MODE == 1 or MODE == 2 or MODE == 3 or MODE == 4:
        if MODE == 1:
            scale = tl.maximum(peak / 448.0, 1e-12)
        elif MODE == 2:
            scale = tl.exp2(
                tl.maximum(-126.0, tl.minimum(127.0, tl.ceil(tl.log2(tl.maximum(peak, 1.0e-30) / 448.0))))
            )
        elif MODE == 3:
            scale = tl.load(Global + b // PER_E).to(tl.float32) * 6.0
        else:
            scale = tl.full((ROWS,), 0.125, tl.float32)
        fp = tl.minimum(448.0, tl.maximum(-448.0, z / scale[:, None])).to(tl.float8e4nv)
        codes = fp.to(tl.float32)
    else:
        scale = tl.where(peak > 0, peak / 127.0, 1.0)
        codes = libdevice.rint(tl.maximum(-127.0, tl.minimum(127.0, z / scale[:, None])))
        if MODE == 7:
            num = tl.sum(codes * z, 1)
            denom = tl.sum(codes * codes, 1)
            scale = tl.where(denom > 0, num / denom, 1.0)
    tl.store(Out + ix, codes.reshape((ROWS * B,)))
    tl.store(S + b, scale)


def bs(mode: str, k: int) -> int:
    return 32 if mode == "mx32" else 64 if mode in ("i64", "ls64") else k


def qalloc_shape(shape, device, mode: str, native: bool):
    numel = 1
    for dim in shape:
        numel *= dim
    typ = t.bfloat16 if (not native or mode == "bf") else t.int8 if MAP[mode] >= 5 else t.float8_e4m3fn
    return (
        t.empty(shape, device=device, dtype=typ),
        t.empty((numel // bs(mode, shape[-1]),), device=device, dtype=t.float32),
    )


def qalloc(data, mode: str, native: bool):
    return qalloc_shape(data.shape, data.device, mode, native)


def encode(data, mode: str, storage, global_scale=None):
    if mode == "bf":
        return data, storage[1]
    codes, scales = storage
    b = bs(mode, data.size(-1))
    rows = max(1, 1024 // b)
    if data.numel() % (rows * b):
        rows = 1
    if not (data.is_contiguous() and data.numel() % b == 0 and codes.numel() >= data.numel()
            and scales.numel() >= data.numel() // b and codes.is_contiguous() and scales.is_contiguous()
            and data.device == codes.device == scales.device and scales.dtype == t.float32
            and codes.dtype == t.int8 and data.dtype == t.bfloat16):
        raise ValueError("Invalid input buffer layout for INT8 activation quantization")
    _quant[(data.numel() // (rows * b),)](
        data,
        codes,
        scales,
        global_scale if mode == "flat" else data,
        b,
        rows,
        MAP[mode],
        data.size(-2),
        num_warps=4,
    )
    return codes, scales


@triton.jit
def _tiles(Ends, tile, M: tl.constexpr):
    lanes = tl.arange(0, 8)
    end = tl.load(Ends + lanes)
    start = tl.load(Ends + lanes - 1, lanes > 0, 0)
    ranks = tl.cumsum(tl.cdiv(end - start, M), 0)
    expert = tl.sum((tile >= ranks).to(tl.int32), 0)
    prev = tl.sum(tl.where(lanes == expert - 1, ranks, 0), 0)
    lo = tl.sum(tl.where(lanes == expert, start, 0), 0)
    hi = tl.sum(tl.where(lanes == expert, end, 0), 0)
    return expert, lo + (tile - prev) * M, hi


@triton.jit
def _gu_h8(
    X,
    W,
    Ends,
    Hidden,
    IDX,
    XS,
    WS,
    HS,
    FH: tl.constexpr,
    H: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    XQ: tl.constexpr,
    WQ: tl.constexpr,
    PER_K: tl.constexpr,
    INT: tl.constexpr,
):
    pid = tl.program_id(0)
    e, base, hi = _tiles(Ends, pid // (2048 // BN), BM)
    if e >= 8:
        return
    m = base + tl.arange(0, BM)
    n = (pid % (2048 // BN)) * BN + tl.arange(0, BN)
    row = tl.load(IDX + m, m < hi, 0).to(tl.int32) // 8 * 4 + H
    g = tl.zeros((BM, BN), tl.float32)
    u = tl.zeros((BM, BN), tl.float32)
    if INT and not PER_K:
        ig = tl.zeros((BM, BN), tl.int32)
        iu = tl.zeros((BM, BN), tl.int32)
    for j in range(512 // BK):
        k = j * BK + tl.arange(0, BK)
        x = tl.load(X + row[:, None] * 512 + k[None, :], m[:, None] < hi, 0.0)
        ptr = W + (e * 4096 + n[:, None]) * 512 + k[None, :]
        w1 = tl.load(ptr)
        w2 = tl.load(ptr + 2048 * 512)
        if PER_K:
            if INT:
                p = tl.dot(x, tl.trans(w1), out_dtype=tl.int32).to(tl.float32)
                q = tl.dot(x, tl.trans(w2), out_dtype=tl.int32).to(tl.float32)
            else:
                p = tl.dot(x, tl.trans(w1))
                q = tl.dot(x, tl.trans(w2))
            if XQ:
                ax = tl.load(XS + row * (512 // BK) + j, m < hi, 0.0)
                p = p * ax[:, None]
                q = q * ax[:, None]
            if WQ:
                t1 = tl.load(WS + (e * 4096 + n) * (512 // BK) + j)
                t2 = tl.load(WS + (e * 4096 + n + 2048) * (512 // BK) + j)
                p = p * t1[None, :]
                q = q * t2[None, :]
            g += p
            u += q
        elif INT:
            ig = tl.dot(x, tl.trans(w1), ig, out_dtype=tl.int32)
            iu = tl.dot(x, tl.trans(w2), iu, out_dtype=tl.int32)
        else:
            g = tl.dot(x, tl.trans(w1), g)
            u = tl.dot(x, tl.trans(w2), u)
    if not PER_K:
        if INT:
            g = ig.to(tl.float32)
            u = iu.to(tl.float32)
        if XQ:
            ax = tl.load(XS + row, m < hi, 0.0)
            g *= ax[:, None]
            u *= ax[:, None]
        if WQ:
            g *= tl.load(WS + e * 4096 + n)[None, :]
            u *= tl.load(WS + e * 4096 + n + 2048)[None, :]
    g = tl.minimum(g.to(tl.bfloat16).to(tl.float32), 7.0)
    u = tl.minimum(7.0, tl.maximum(-7.0, u.to(tl.bfloat16).to(tl.float32)))
    z = (g * tl.sigmoid(g * 1.702) * (u + 1.0)).to(tl.bfloat16)
    if FH > 0:
        f = z.to(tl.float32)
        peak = tl.max(tl.abs(f), 1)
        scale = tl.where(peak > 0, peak / 127.0, 1.0)
        codes = libdevice.rint(tl.maximum(-127.0, tl.minimum(127.0, f / scale[:, None])))
        if FH == 2:
            d = tl.sum(codes * codes, 1)
            scale = tl.where(d > 0, tl.sum(codes * f, 1) / d, 1.0)
        tl.store(Hidden + m[:, None] * 2048 + n[None, :], codes, m[:, None] < hi)
        tl.store(HS + m * 32 + pid % 32, scale, m < hi)
    else:
        tl.store(Hidden + m[:, None] * 2048 + n[None, :], z, m[:, None] < hi)


@triton.jit
def _down_scaled(
    X,
    W,
    Ends,
    Y,
    XS,
    WS,
    BN: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    XQ: tl.constexpr,
    WQ: tl.constexpr,
    PER_K: tl.constexpr,
    INT: tl.constexpr,
):
    pid = tl.program_id(0)
    e, base, hi = _tiles(Ends, pid // (512 // BN), BM)
    if e >= 8:
        return
    m = base + tl.arange(0, BM)
    n = (pid % (512 // BN)) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    if INT and not PER_K:
        ia = tl.zeros((BM, BN), tl.int32)
    for j in range(2048 // BK):
        k = j * BK + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * 2048 + k[None, :], m[:, None] < hi, 0.0)
        w = tl.load(W + (e * 512 + n[:, None]) * 2048 + k[None, :])
        if PER_K:
            if INT:
                p = tl.dot(x, tl.trans(w), out_dtype=tl.int32).to(tl.float32)
            else:
                p = tl.dot(x, tl.trans(w))
            if XQ:
                p *= tl.load(XS + m * (2048 // BK) + j, m < hi, 0.0)[:, None]
            if WQ:
                p *= tl.load(WS + (e * 512 + n) * (2048 // BK) + j)[None, :]
            acc += p
        elif INT:
            ia = tl.dot(x, tl.trans(w), ia, out_dtype=tl.int32)
        else:
            acc = tl.dot(x, tl.trans(w), acc)
    if not PER_K:
        if INT:
            acc = ia.to(tl.float32)
        if XQ:
            acc *= tl.load(XS + m, m < hi, 0.0)[:, None]
        if WQ:
            acc *= tl.load(WS + e * 512 + n)[None, :]
    tl.store(Y + m[:, None] * 512 + n[None, :], acc, m[:, None] < hi)


@triton.jit
def _direct_decode(
    Q,
    S,
    G,
    LUT,
    OUT,
    SCALE,
    N: tl.constexpr,
    K2: tl.constexpr,
    B: tl.constexpr,
    LS: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * (TILE // 2) + tl.arange(0, TILE // 2)
    row = i // K2
    c = (i % K2) // 8
    off = (((row // 128) * (K2 // 32) + c // 4) * 32 + row % 32) * 16 + (row % 128) // 32 * 4 + c % 4
    code = tl.load(Q + i).to(tl.int32)
    scale = tl.load(S + off).to(tl.float32) * tl.load(G + row // N).to(tl.float32)
    a = tl.load(LUT + code * 2) * scale
    b = tl.load(LUT + code * 2 + 1) * scale
    f = tl.interleave(a, b).to(tl.bfloat16).to(tl.float32).reshape((TILE // B, B))
    peak = tl.max(tl.abs(f), 1)
    d = tl.where(peak > 0, peak / 127.0, 1.0)
    z = libdevice.rint(tl.maximum(-127.0, tl.minimum(127.0, f / d[:, None])))
    if LS:
        den = tl.sum(z * z, 1)
        d = tl.where(den > 0, tl.sum(z * f, 1) / den, 1.0)
    tl.store(OUT + pid * TILE + tl.arange(0, TILE), z.reshape((TILE,)))
    tl.store(SCALE + pid * (TILE // B) + tl.arange(0, TILE // B), d)


def unpack8(weights, offset: int, buf, scratch, lut, mode: str):
    if mode == "bf":
        return ref.decode(weights, offset, buf, lut), lut
    if mode not in ("ls64", "i64", "irow"):
        raise ValueError(f"Unsupported weight quantization mode: {mode}")
    sl = slice(offset, offset + 8)
    w = weights.nvfp4_weight[sl]
    codes, scales = scratch
    b = bs(mode, w.shape[2] * 2)
    if not (w.shape[0] == 8 and w.is_contiguous() and codes.is_contiguous() and scales.is_contiguous()
            and codes.numel() >= 2 * w.numel() and scales.numel() >= 2 * w.numel() // b
            and codes.dtype == t.int8 and scales.dtype == t.float32 and w.device == codes.device == scales.device):
        raise ValueError("Invalid INT8 weight scratch buffers")
    tile = max(1024, b)
    _direct_decode[(2 * w.numel() // tile,)](
        w,
        weights.nvfp4_scales[sl],
        weights.nvfp4_global_scale[sl],
        lut,
        codes,
        scales,
        w.shape[1],
        w.shape[2],
        b,
        mode == "ls64",
        tile,
        num_warps=4,
    )
    return codes, scales


def fused(m, x, lut, recipe=DEFAULT_RECIPE, native: bool = True, pr=None, asm=None, config=DEFAULT_CONFIG):
    validate_recipe(recipe)
    S, H, D = x.shape
    if x.dtype != t.bfloat16 or not native:
        raise ValueError("Native INT8 MoE requires BF16 input")
    if not (x.is_contiguous() and H == 4 and D == 512):
        raise ValueError(
            f"Unsupported EP4 activation layout for INT8 MoE: shape={tuple(x.shape)}, contiguous={x.is_contiguous()}"
        )
    validate_int8_moe_tokens(S)
    qx, qg, qh, qd = recipe
    if native and ((qx == "bf") != (qg == "bf") or (qh == "bf") != (qd == "bf")):
        raise ValueError(f"Mismatched native INT8/BF16 operands in MoE recipe: {recipe}")
    cap = 65536
    if pr:
        pr.mark(None)
    raw = fma(x, m.router.weight.view(4, 256, 512), (128, 128, 16, 8, 2, 0))
    probs, ids = finish(m, raw, m.router_tile)
    del raw
    if pr:
        pr.mark("router")
    flat = ids.view(H, -1)
    order = t.argsort(flat, dim=1, stable=True)
    inv = t.empty_like(order)
    inv.scatter_(1, order, t.arange(order.size(1), device=x.device).expand_as(order))
    count = t.zeros(H, 256, device=x.device, dtype=t.int32)
    count.scatter_add_(1, flat, t.ones_like(flat, dtype=t.int32))
    ends = count.cumsum(1, dtype=t.int32)
    bounds = ends[:, 7::8].tolist()
    del ids, flat, count
    y = x.new_empty((S * 8, 512))
    # P1-05: allocate BF16 scratch buffers lazily only when a BF16 stage is requested.
    gu = x.new_empty(8 * 4096 * 512) if qg == "bf" else None
    down = x.new_empty(8 * 512 * 2048) if qd == "bf" else None
    hidden = x.new_empty((cap, 2048)) if qh == "bf" else None

    def work(shape, mode):
        return (None, lut) if mode == "bf" else qalloc_shape(shape, x.device, mode, native)

    xbuf = work(x.shape, qx)
    wbuf = work((8, 4096, 512), qg)
    dbuf = work((8, 512, 2048), qd)
    hbuf = work((cap, 2048), qh)
    if pr:
        pr.mark("sort")
    xb, xs = encode(x, qx, xbuf)
    if pr:
        pr.mark("quant_X")
    ax = bs(qx, 512)
    wx = bs(qg, 512)
    ah = bs(qh, 2048)
    wd = bs(qd, 2048)
    group_gu = min(ax, wx) < 512
    group_d = min(ah, wd) < 2048
    ig = native and MAP[qg] >= 5
    idn = native and MAP[qd] >= 5
    kg = min(ax, wx) if group_gu else 32 if qx == "bf" else 64
    kd = min(ah, wd) if group_d else 64
    bg, bd, ng, nd = config or ((64 if group_gu else 128), (64 if group_d else 128), 2, 2)
    for h in range(H):
        lo = 0
        feed = xb[:, h]
        xsc = xs[h * (512 // ax) :] if qx != "bf" else xs
        for g, hi in enumerate(bounds[h]):
            if hi == lo:
                continue
            e = h * 256 + 8 * g
            gw, gs = unpack8(m.W_gate_up, e, gu, wbuf, lut, qg)
            dw, ds = unpack8(m.W_down, e, down, dbuf, lut, qd)
            if pr:
                pr.mark("unpack8")
            for a in range(lo, hi, cap):
                b = min(hi, a + cap)
                n = b - a
                idx = order[h, a:b]
                offs = (ends[h, 8 * g : 8 * g + 8] - a).clamp_(0, n)
                if pr:
                    pr.mark("pack")
                hz, hs = (hidden, lut) if qh == "bf" else hbuf
                fh = {"bf": 0, "ls64": 2, "i64": 1}[qh]
                fg = _gu_h8[((triton.cdiv(n, bg) + 7) * 32,)](
                    feed,
                    gw,
                    offs,
                    hz,
                    idx,
                    xsc,
                    gs,
                    hs,
                    fh,
                    0,
                    64,
                    bg,
                    kg,
                    qx != "bf",
                    qg != "bf",
                    group_gu,
                    ig,
                    num_warps=4,
                    num_stages=ng,
                )
                if pr:
                    pr.mark("gate_up_sw_quant")
                if qh == qd == "bf":
                    fd = ref._fused_down_kernel[((triton.cdiv(n, 128) + 7) * 4,)](
                        hz, dw, offs, y[a:b], 128, 128, 64, num_warps=4, num_stages=2
                    )
                else:
                    fd = _down_scaled[((triton.cdiv(n, bd) + 7) * 4,)](
                        hz,
                        dw,
                        offs,
                        y[a:b],
                        hs,
                        ds,
                        128,
                        bd,
                        kd,
                        qh != "bf",
                        qd != "bf",
                        group_d,
                        idn,
                        num_warps=4,
                        num_stages=nd,
                    )
                if asm is not None and not asm:
                    asm.update(gu=fg, down=fd)
                if pr:
                    pr.mark("down")
            lo = hi
        if lo != S * 8:
            raise RuntimeError(f"INT8 MoE routing count mismatch: {lo} != {S * 8}")
        _gather[(S,)](y, inv[h], probs[h], x[:, h], H)
        if pr:
            pr.mark("gather")
    return x


__all__ = [
    "DEFAULT_CONFIG",
    "DEFAULT_RECIPE",
    "MAP",
    "MAX_INT8_MOE_TOKENS",
    "fused",
    "use_int8_step",
    "validate_int8_moe_tokens",
]
