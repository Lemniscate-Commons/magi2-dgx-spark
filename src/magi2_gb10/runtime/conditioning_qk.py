# SPDX-License-Identifier: Apache-2.0
"""Orthogonal QK mixing with FP32 correction before applying MAGI sinks."""

import torch
import triton
import triton.language as tl
from magi2_gb10.runtime.sparse_attn_sm121 import _sink_scale_kernel, dense_attention_with_sinks


@triton.jit
def _restore(
    Q,
    M,
    L,
    STRIDE: tl.constexpr,
    N,
    LS: tl.constexpr,
    SM: tl.constexpr,
    B: tl.constexpr,
):
    h = tl.program_id(1)
    idx = tl.program_id(0) * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    x = tl.load(Q + idx[:, None] * STRIDE + h * 128 + d[None, :], idx[:, None] < N, 0.0).to(tl.float32)
    m = tl.load(M + (h // 8) * 128 + d)
    delta = tl.sum(x * m[None, :], axis=1) * SM
    val = tl.load(L + h * LS + idx, idx < N, 0.0)
    tl.store(L + h * LS + idx, val + delta, idx < N)


def transform(q, k):
    # Centring is undone after the attention call using the original Q, in FP32.
    km = k.mean(dim=0, dtype=torch.float32).contiguous()
    y = k.float().sub_(km[None])
    a, b = q.half(), y.half()
    # Clean Sylvester recursion. Frozen signs, never consume the denoising RNG.
    gen = torch.Generator("cpu").manual_seed(1)
    signs = torch.randint(0, 2, (128,), generator=gen).mul_(2).sub_(1).float()
    mat = torch.ones(1, 1)
    for _ in range(7):
        mat = torch.cat([torch.cat([mat, mat], 1), torch.cat([mat, -mat], 1)], 0)
    rotation = (mat * signs[:, None] * (128**-0.5)).to(q.device, torch.float16)
    a = (a.view(-1, 128) @ rotation).view_as(q)
    b = (b.view(-1, 128) @ rotation).view_as(k)
    return a.contiguous(), b.contiguous(), km


def corrected(q, k, v, s, lo, hi):
    import sageattention

    sc = 128**-0.5
    a, b, km = transform(q, k)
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
    if l.shape[:2] != (1, 16) or l.shape[-1] < len(q) or l.stride(-1) != 1 or y.shape != (1, *q.shape):
        raise RuntimeError("Expected natural-log LSE and NHD output for 16 query heads")
    _restore[(triton.cdiv(len(q), 16), 16)](q, km, l, q.stride(0), len(q), l.stride(1), sc, 16, num_warps=4)
    result = y[0].to(torch.bfloat16).contiguous()
    _sink_scale_kernel[(len(q), 16)](result, l, s, 16, 128, l.stride(1), num_warps=1)
    if hi > lo:
        result[lo:hi] = dense_attention_with_sinks(q[lo:hi].contiguous(), k, v, s, sc)
    return result
