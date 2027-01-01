# SPDX-License-Identifier: Apache-2.0
"""Q/K rotation and the BF16-compatible sink epilogue for the SM121 dense path."""

from functools import lru_cache
import torch as t
import triton
import triton.language as tl
from magi2_gb10.runtime.conditioning_qk import _restore
from magi2_gb10.runtime.sparse_attn_sm121 import dense_attention_with_sinks


@lru_cache(maxsize=8)
def matrix(device, seed=1):
    gen = t.Generator("cpu").manual_seed(seed)
    signs = t.randint(0, 2, (128,), generator=gen).mul_(2).sub_(1).float()
    rot = t.ones((1, 1))
    for i in range(7):
        even = t.cat((rot, rot), dim=1)
        odd = t.cat((rot, -rot), dim=1)
        rot = t.cat((even, odd), dim=0)
    return (rot * signs[:, None] * (128.0**-0.5)).to(device=device, dtype=t.float16)


@triton.jit
def _rotate(
    X,
    ROT,
    KM,
    Y,
    N,
    SHIFT: tl.constexpr,
    H: tl.constexpr,
    SX: tl.constexpr,
    B: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    i = m * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    a = tl.load(X + i[:, None] * SX + h * 128 + d[None, :], i[:, None] < N, 0.0).to(tl.float32)
    if SHIFT:
        mean = tl.load(KM + h * 128 + d)
        a -= mean[None, :]
    r = tl.load(ROT + d[:, None] * 128 + d[None, :])
    z = tl.dot(a.to(tl.float16), r, out_dtype=tl.float32)
    tl.store(Y + (i[:, None] * H + h) * 128 + d[None, :], z.to(tl.float16), i[:, None] < N)


def rotate(q, k):
    km = k.mean(0, dtype=t.float32).contiguous()
    r = matrix(q.device, 1)
    a = t.empty(q.shape, dtype=t.float16, device=q.device)
    b = t.empty(k.shape, dtype=t.float16, device=k.device)
    for src, dst, sub in [(q, a, False), (k, b, True)]:
        if not (src.stride(-1) == 1 and src.stride(-2) == 128):
            raise ValueError('rotation12: src.stride(-1) == 1 and src.stride(-2) == 128')
        _rotate[(triton.cdiv(len(src), 64), src.size(1))](
            src,
            r,
            km,
            dst,
            len(src),
            sub,
            src.size(1),
            src.stride(0),
            64,
            num_warps=4,
            num_stages=1,
        )
    return a, b, km


@triton.jit
def _post(Y, L, S, OUT, N, STRIDE: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    # Emulate the original explicit BF16 rounding *before* the sigmoid multiply.
    i = tl.program_id(0) * B + tl.arange(0, B)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    offset = (i[:, None] * H + h) * 128 + d[None, :]
    val = tl.load(Y + offset, i[:, None] < N, 0.0).to(tl.float32).to(tl.bfloat16).to(tl.float32)
    w = tl.sigmoid(tl.load(L + h * STRIDE + i, i < N, 0.0) - tl.load(S + h))
    tl.store(OUT + offset, (val * w[:, None]).to(tl.bfloat16), i[:, None] < N)


def output(q, padded):
    n, h, d = q.shape
    out = t.empty(((n + 3) // 4 * 4 if padded else n, h, d), device=q.device, dtype=q.dtype)
    if n < len(out):
        out[n:].zero_()
    return out


def dense(q, k, v, s, lo, hi, padded=False):
    import sageattention

    a, b, km = rotate(q, k)
    sc = 128.0**-0.5
    y, l = sageattention.sageattn_qk_int8_pv_fp8_cuda(
        a[None],
        b[None],
        v.half().contiguous()[None],
        tensor_layout="NHD",
        qk_quant_gran="per_warp",
        pv_accum_dtype="fp32+fp32",
        smooth_k=False,
        sm_scale=sc,
        return_lse=True,
    )
    del a, b
    n = len(q)
    if not (y.is_contiguous()
        and tuple(y.shape) == (1, n, 16, 128)
        and y.dtype == t.float16
        and l.shape == (1, 16, n)
        and l.stride(-1) == 1):
        raise ValueError('rotation12: y.is_contiguous() and tuple(y.shape) == (1, n, 16, 128) and y.dtype == t.float16 and l.shape == (1, 16, n) and l.stride(-1) == 1')
    _restore[(triton.cdiv(n, 16), 16)](q, km, l, q.stride(0), n, l.stride(1), sc, 16, num_warps=4)
    out = output(q, padded)
    _post[(triton.cdiv(n, 16), 16)](y, l, s, out, n, l.stride(1), 16, 16, num_warps=4)
    del y
    if hi > lo:
        out[lo:hi] = dense_attention_with_sinks(q[lo:hi].contiguous(), k, v, s, sc)
    return out


def dense_bf_padded(q, k, v, s, scale):
    n = len(q)
    y, l, *_ = t.ops.aten._flash_attention_forward.default(
        q[None], k[None], v[None], None, None, n, len(k), 0.0, False, False, scale=scale
    )
    if not (y.is_contiguous() and l.stride(-1) == 1 and y.dtype == t.bfloat16):
        raise ValueError('rotation12: y.is_contiguous() and l.stride(-1) == 1 and y.dtype == t.bfloat16')
    dst = output(q, True)
    _post[(triton.cdiv(n, 16), 16)](y, l, s, dst, n, l.stride(1), 16, 16, num_warps=4)
    return dst
