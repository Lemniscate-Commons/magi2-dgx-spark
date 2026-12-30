# SPDX-License-Identifier: Apache-2.0
"""Four local router heads with strict IEEE accumulation, without allocating an FP32 activation slab."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _fma(
    X,
    W,
    S,
    N,
    SX: tl.constexpr,
    SH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SIG: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    h = tl.program_id(1)
    j = tl.program_id(2) * BN + tl.arange(0, BN)
    y = tl.zeros((BM, BN), tl.float32)
    for i in range(512 // BK):
        k = i * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None] * SX + h * SH + k[None, :], m[:, None] < N, 0.0).to(tl.float32)
        b = tl.load(W + (h * 256 + j[:, None]) * 512 + k[None, :]).to(tl.float32)
        y = tl.dot(a, tl.trans(b), y, input_precision="ieee")
    if SIG:
        y = tl.div_rn(1.0, 1.0 + tl.extra.cuda.libdevice.exp(-y))
    tl.store(S + (h * N + m[:, None]) * 256 + j[None, :], y, m[:, None] < N)


@triton.jit
def _unrolled8(S, Bias, Ids, Values, NeedsTorch, N, ROWS: tl.constexpr, SIG: tl.constexpr):
    ix = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    h = tl.program_id(1)
    j = tl.arange(0, 256)
    raw = tl.load(S + (h * N + ix[:, None]) * 256 + j[None, :], ix[:, None] < N, 0.0)
    if SIG:
        v = tl.div_rn(1.0, 1.0 + tl.extra.cuda.libdevice.exp(-raw))
    else:
        v = raw
    z = v + tl.load(Bias + h * 256 + j)[None, :]
    key = z.to(tl.int32, bitcast=True)
    ordered = key ^ ((key >> 31) & 0x7FFFFFFF)
    # Keep the high bits in the key, then revisit any ties before use.
    high = ordered & (-256)
    code = high + (255 - j[None, :])
    best = tl.topk(code, 16, dim=1)
    lane = tl.arange(0, 8)
    dest = tl.broadcast_to(lane[None, :], (ROWS, 8))
    chosen = tl.gather(best, dest, axis=1)
    following = tl.gather(best, dest + 1, axis=1)
    tie = tl.max(((chosen >> 8) == (following >> 8)).to(tl.int32), axis=1)
    tl.store(NeedsTorch + h * N + ix, tie, ix < N)
    ids = 255 - (chosen & 255).to(tl.int32)
    values = tl.gather(v, ids, axis=1)
    ptr = (h * N + ix[:, None]) * 8 + lane[None, :]
    tl.store(Ids + ptr, ids, ix[:, None] < N)
    tl.store(Values + ptr, values, ix[:, None] < N)


def finish(m, raw, tile=8, use_sig=True, stats=None):
    h, n, width = raw.shape
    if h != 4 or width != 256 or tile not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Invalid router tile or layout")
    bias = m.router.expert_bias.view(h, 256)
    ids = torch.empty((h, n, 8), device=raw.device, dtype=torch.long)
    vals = torch.empty_like(ids, dtype=torch.float32)
    needs = torch.empty((h, n), device=raw.device, dtype=torch.bool)
    _unrolled8[(triton.cdiv(n, tile), 4)](
        raw,
        bias,
        ids,
        vals,
        needs,
        n,
        tile,
        use_sig,
        num_warps=4 if tile >= 4 else 1,
        num_stages=1,
    )
    locations = needs.view(-1).nonzero().view(-1)
    if stats is not None:
        stats["ties"] = locations.numel()
    if locations.numel():
        shortlist = raw.view(-1, 256).index_select(0, locations)
        if use_sig:
            shortlist.sigmoid_()
        ref = (shortlist + bias[locations // n]).topk(8, dim=-1).indices
        ids.view(-1, 8).index_copy_(0, locations, ref)
        vals.view(-1, 8).index_copy_(0, locations, shortlist.gather(1, ref))
    return F.normalize(vals, p=1, dim=-1, eps=1e-12) * m.route_scale, ids


def fma(x, w, cfg):
    n = len(x)
    bm, bn, bk, nw, ns, sig = cfg
    s = torch.empty((4, n, 256), device=x.device, dtype=torch.float32)
    _fma[(triton.cdiv(n, bm), 4, 256 // bn)](
        x,
        w,
        s,
        n,
        x.stride(0),
        x.stride(1),
        bm,
        bn,
        bk,
        sig,
        num_warps=nw,
        num_stages=ns,
    )
    return s
