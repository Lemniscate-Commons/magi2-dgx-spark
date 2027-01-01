"""MAGI-2 on four SM121 nodes.

Fused BF16 mHC projection approximates the original FP32 reduction. Attention
keeps audio/text query rows exact and dispatches dense layers by profile.
Sparse video and reference rows can still affect audio in later layers.
The optional MagCache policy must be calibrated on an uncached run.
"""

from __future__ import annotations

from magi2_gb10.runtime.startup import policy
from typing import Optional

from magi2_gb10.runtime import sparse_attn_sm121 as sparse
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from magi2_gb10.runtime.sparse_attn_sm121 import SparsePlan


@triton.jit
def _sw(X, Y, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    j = (i // N) * (2 * N) + i % N
    g = tl.minimum(tl.load(X + j).to(tl.float32), 7.0)
    u = tl.maximum(-7.0, tl.minimum(7.0, tl.load(X + j + N).to(tl.float32)))
    tl.store(Y + i, g * tl.sigmoid(1.702 * g) * (u + 1.0))


def sw(x, out=None):
    n = x.shape[1] // 2
    if not (x.is_contiguous() and n % 512 == 0):
        raise ValueError('p0_kernels: x.is_contiguous() and n % 512 == 0')
    if out is None:
        out = x.new_empty((len(x), n))
    _sw[(out.numel() // 512,)](x, out, n, 512)
    return out


@triton.jit
def _sink(H, R, P):
    t = tl.program_id(0) * 4 + tl.arange(0, 4)
    i = tl.arange(0, 4)
    j = tl.arange(0, 4)
    o = t[:, None, None] * 16 + i[None, :, None] * 4 + j[None, None, :]
    a = tl.load(H + o + t[:, None, None] * 8 + 8)
    a = tl.exp(a - tl.max(a, 2)[:, :, None])
    a = a / tl.sum(a, 2)[:, :, None] + 1.0e-12
    for k in range(20):
        a = a / (tl.sum(a, 1)[:, None, :] + 1.0e-12)
        a = a / (tl.sum(a, 2)[:, :, None] + 1.0e-12)
    tl.store(R + o, a)
    b = tl.arange(0, 8)
    tl.store(
        P + t[:, None] * 8 + b[None, :],
        tl.sigmoid(tl.load(H + t[:, None] * 24 + b[None, :])) * tl.where(b[None, :] >= 4, 2.0, 1.0),
    )


@triton.jit
def _mix(S, P, R, X, D: tl.constexpr, POST: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * B + tl.arange(0, B)
    base = S + t * 4 * D + j
    a = tl.load(base).to(tl.float32)
    b = tl.load(base + D).to(tl.float32)
    c = tl.load(base + 2 * D).to(tl.float32)
    d = tl.load(base + 3 * D).to(tl.float32)
    if POST:
        out = tl.load(X + t * D + j).to(tl.float32)
        for k in tl.static_range(4):
            ptr = R + t * 16 + k * 4
            val = (
                a * tl.load(ptr).to(tl.float32)
                + b * tl.load(ptr + 1).to(tl.float32)
                + c * tl.load(ptr + 2).to(tl.float32)
                + d * tl.load(ptr + 3).to(tl.float32)
            )
            tl.store(base + k * D, val + out * tl.load(P + t * 8 + 4 + k).to(tl.float32))
    else:
        p = P + t * 8
        val = (
            a * tl.load(p).to(tl.float32)
            + b * tl.load(p + 1).to(tl.float32)
            + c * tl.load(p + 2).to(tl.float32)
            + d * tl.load(p + 3).to(tl.float32)
        )
        tl.store(X + t * D + j, val)


@triton.jit
def _mhc_fused_boundary_kernel(
    S,
    P,
    R,
    OUT,
    W,
    BIAS,
    H_OUT,
    T,
    D: tl.constexpr,
    DO_POST: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Single-pass post_mix + inv_rms + two-part BF16 TC projection for next mHC."""
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    mask_m = offs_m < T
    offs_n = tl.arange(0, 32)
    mask_n = offs_n < 24

    if DO_POST:
        p0v = tl.load(P + offs_m * 8 + 4, mask=mask_m, other=0.0).to(tl.float32)
        p1v = tl.load(P + offs_m * 8 + 5, mask=mask_m, other=0.0).to(tl.float32)
        p2v = tl.load(P + offs_m * 8 + 6, mask=mask_m, other=0.0).to(tl.float32)
        p3v = tl.load(P + offs_m * 8 + 7, mask=mask_m, other=0.0).to(tl.float32)

        r00 = tl.load(R + offs_m * 16 + 0, mask=mask_m, other=0.0).to(tl.float32)
        r01 = tl.load(R + offs_m * 16 + 1, mask=mask_m, other=0.0).to(tl.float32)
        r02 = tl.load(R + offs_m * 16 + 2, mask=mask_m, other=0.0).to(tl.float32)
        r03 = tl.load(R + offs_m * 16 + 3, mask=mask_m, other=0.0).to(tl.float32)

        r10 = tl.load(R + offs_m * 16 + 4, mask=mask_m, other=0.0).to(tl.float32)
        r11 = tl.load(R + offs_m * 16 + 5, mask=mask_m, other=0.0).to(tl.float32)
        r12 = tl.load(R + offs_m * 16 + 6, mask=mask_m, other=0.0).to(tl.float32)
        r13 = tl.load(R + offs_m * 16 + 7, mask=mask_m, other=0.0).to(tl.float32)

        r20 = tl.load(R + offs_m * 16 + 8, mask=mask_m, other=0.0).to(tl.float32)
        r21 = tl.load(R + offs_m * 16 + 9, mask=mask_m, other=0.0).to(tl.float32)
        r22 = tl.load(R + offs_m * 16 + 10, mask=mask_m, other=0.0).to(tl.float32)
        r23 = tl.load(R + offs_m * 16 + 11, mask=mask_m, other=0.0).to(tl.float32)

        r30 = tl.load(R + offs_m * 16 + 12, mask=mask_m, other=0.0).to(tl.float32)
        r31 = tl.load(R + offs_m * 16 + 13, mask=mask_m, other=0.0).to(tl.float32)
        r32 = tl.load(R + offs_m * 16 + 14, mask=mask_m, other=0.0).to(tl.float32)
        r33 = tl.load(R + offs_m * 16 + 15, mask=mask_m, other=0.0).to(tl.float32)

    acc_h = tl.zeros([BM, 32], dtype=tl.float32)
    sum_sq = tl.zeros([BM], dtype=tl.float32)

    offs_k0 = tl.arange(0, BK)
    stride_s_row = 4 * D
    w_n_off = offs_n[:, None].to(tl.int64) * (4 * D)

    for c0 in range(0, D, BK):
        offs_c = c0 + offs_k0
        s_row_base = offs_m[:, None].to(tl.int64) * stride_s_row + offs_c[None, :]
        a = tl.load(S + s_row_base + 0 * D, mask=mask_m[:, None], other=0.0).to(tl.float32)
        b = tl.load(S + s_row_base + 1 * D, mask=mask_m[:, None], other=0.0).to(tl.float32)
        c = tl.load(S + s_row_base + 2 * D, mask=mask_m[:, None], other=0.0).to(tl.float32)
        d = tl.load(S + s_row_base + 3 * D, mask=mask_m[:, None], other=0.0).to(tl.float32)

        if DO_POST:
            ov = tl.load(
                OUT + offs_m[:, None].to(tl.int64) * D + offs_c[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            y0 = (
                a * r00[:, None] + b * r01[:, None] + c * r02[:, None] + d * r03[:, None] + ov * p0v[:, None]
            ).to(tl.bfloat16)
            y1 = (
                a * r10[:, None] + b * r11[:, None] + c * r12[:, None] + d * r13[:, None] + ov * p1v[:, None]
            ).to(tl.bfloat16)
            y2 = (
                a * r20[:, None] + b * r21[:, None] + c * r22[:, None] + d * r23[:, None] + ov * p2v[:, None]
            ).to(tl.bfloat16)
            y3 = (
                a * r30[:, None] + b * r31[:, None] + c * r32[:, None] + d * r33[:, None] + ov * p3v[:, None]
            ).to(tl.bfloat16)
            tl.store(S + s_row_base + 0 * D, y0, mask=mask_m[:, None])
            tl.store(S + s_row_base + 1 * D, y1, mask=mask_m[:, None])
            tl.store(S + s_row_base + 2 * D, y2, mask=mask_m[:, None])
            tl.store(S + s_row_base + 3 * D, y3, mask=mask_m[:, None])
            f0, f1, f2, f3 = (
                y0.to(tl.float32),
                y1.to(tl.float32),
                y2.to(tl.float32),
                y3.to(tl.float32),
            )
        else:
            y0, y1, y2, y3 = (
                a.to(tl.bfloat16),
                b.to(tl.bfloat16),
                c.to(tl.bfloat16),
                d.to(tl.bfloat16),
            )
            f0, f1, f2, f3 = a, b, c, d

        sum_sq += tl.sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3, axis=1)

        wf0 = tl.load(W + w_n_off + (0 * D + offs_c)[None, :], mask=mask_n[:, None], other=0.0)
        wh0 = wf0.to(tl.bfloat16)
        acc_h = tl.dot(y0, tl.trans(wh0), acc_h)
        acc_h = tl.dot(y0, tl.trans((wf0 - wh0.to(tl.float32)).to(tl.bfloat16)), acc_h)

        wf1 = tl.load(W + w_n_off + (1 * D + offs_c)[None, :], mask=mask_n[:, None], other=0.0)
        wh1 = wf1.to(tl.bfloat16)
        acc_h = tl.dot(y1, tl.trans(wh1), acc_h)
        acc_h = tl.dot(y1, tl.trans((wf1 - wh1.to(tl.float32)).to(tl.bfloat16)), acc_h)

        wf2 = tl.load(W + w_n_off + (2 * D + offs_c)[None, :], mask=mask_n[:, None], other=0.0)
        wh2 = wf2.to(tl.bfloat16)
        acc_h = tl.dot(y2, tl.trans(wh2), acc_h)
        acc_h = tl.dot(y2, tl.trans((wf2 - wh2.to(tl.float32)).to(tl.bfloat16)), acc_h)

        wf3 = tl.load(W + w_n_off + (3 * D + offs_c)[None, :], mask=mask_n[:, None], other=0.0)
        wh3 = wf3.to(tl.bfloat16)
        acc_h = tl.dot(y3, tl.trans(wh3), acc_h)
        acc_h = tl.dot(y3, tl.trans((wf3 - wh3.to(tl.float32)).to(tl.bfloat16)), acc_h)

    inv_rms = tl.rsqrt(sum_sq * (1.0 / (4.0 * D)) + 1.0e-6)
    bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
    h_val = acc_h * inv_rms[:, None] + bias[None, :]
    tl.store(
        H_OUT + offs_m[:, None].to(tl.int64) * 24 + offs_n[None, :],
        h_val,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def slices(sizes, chunk=2048):
    start = 0
    for m, n in enumerate(sizes):
        for i in range(0, n, chunk):
            yield (
                slice(start + i, start + min(i + chunk, n)),
                [min(n - i, chunk) if j == m else 0 for j in range(len(sizes))],
            )
        start += n


def _run_mhc_proj(s, hc, ctx, do_post=False, p_prev=None, r_prev=None, out_prev=None):
    t, n, d = s.shape
    if not (
        n == 4
        and d % 512 == 0
        and t > 0
        and s.is_contiguous()
        and s.dtype == torch.bfloat16
        and sum(ctx.sizes) == t
        and hc.proj.num_modality in (1, len(ctx.sizes))
        and hc.bias.numel() == 24
        and hc.bias.is_contiguous()
    ):
        raise ValueError("Unsupported mHC layout for 512-wide mix")
    h = torch.empty(((t + 3) // 4 * 4, 24), device=s.device, dtype=torch.float32)
    # Zero padding rows [t : len(h)] so _sink doesn't read garbage
    if len(h) > t:
        h[t:].zero_()
    num_mod = hc.proj.num_modality
    w = hc.proj.weight.view(num_mod, 24, 4 * d)
    b = hc.bias
    p_arg = p_prev if do_post else s  # unused when DO_POST=False
    r_arg = r_prev if do_post else s
    o_arg = out_prev if do_post else s
    if num_mod == 1:
        grid = ((t + 31) // 32,)
        _mhc_fused_boundary_kernel[grid](
            s,
            p_arg,
            r_arg,
            o_arg,
            w[0],
            b,
            h,
            t,
            d,
            do_post,
            32,
            64,
            num_warps=4,
            num_stages=2,
        )
    else:
        start = 0
        for m, cnt in enumerate(ctx.sizes):
            if cnt == 0:
                continue
            sl = slice(start, start + cnt)
            grid = ((cnt + 31) // 32,)
            _mhc_fused_boundary_kernel[grid](
                s[sl],
                p_prev[sl] if do_post else s,
                r_prev[sl] if do_post else s,
                out_prev[sl] if do_post else s,
                w[m],
                b,
                h[sl],
                cnt,
                d,
                do_post,
                32,
                64,
                num_warps=4,
                num_stages=2,
            )
            start += cnt
    r = s.new_empty(len(h), 4, 4)
    p = s.new_empty(len(h), 8)
    _sink[(len(h) // 4,)](h, r, p, num_warps=1)
    y = s.new_empty(t, d)
    _mix[(t, d // 512)](s, p, r, y, d, False, 512)
    return p, r, y


def pre(self, s, ctx):
    return _run_mhc_proj(s, self, ctx, do_post=False)


def post_and_pre(s, p_prev, r_prev, out_prev, next_hc, ctx):
    if not (out_prev.is_contiguous()):
        raise ValueError('p0_kernels: out_prev.is_contiguous()')
    return _run_mhc_proj(s, next_hc, ctx, do_post=True, p_prev=p_prev, r_prev=r_prev, out_prev=out_prev)


def post_mix(s, p, r, out):
    if not (out.is_contiguous()):
        raise ValueError('p0_kernels: out.is_contiguous()')
    _mix[(len(s), s.size(2) // 512)](s, p, r, out, s.size(2), True, 512)


def layer(self, x, rope, ctx):
    """Standalone layer forward (used if called directly outside transformer_forward)."""
    s = x.view(len(x), 4, -1)
    p, r, inp = pre(self.mhc_attn, s, ctx)
    out = self.attention(inp, rope, ctx)
    del inp
    p, r, inp = post_and_pre(s, p, r, out, self.mhc_mlp, ctx)
    del out
    out = self.mlp(inp, ctx)
    del inp
    post_mix(s, p, r, out)
    del out, p, r
    return x


def _project_rows_in_chunks(dest, indices, src, proj, chunk_size):
    total = indices.numel()
    for offset in range(0, total, chunk_size):
        batch_idx = indices[offset : offset + chunk_size]
        if src is None:
            continue
        dest[batch_idx] = proj(src[offset : offset + batch_idx.numel()].float()).to(dest.dtype)


def chunked_pre_adapter(adapter, latents, text_embeds, mod_ids, chunk=2048):
    from inference.model.magi2 import AUDIO, TEXT, VIDEO

    embedded = latents.new_zeros((latents.size(0), adapter.width), dtype=torch.bfloat16)
    text_idx = torch.nonzero(mod_ids.eq(TEXT), as_tuple=False).reshape(-1)
    if text_idx.numel() != text_embeds.size(0):
        raise ValueError("text length mismatch")
    if text_idx.numel():
        _project_rows_in_chunks(embedded, text_idx, text_embeds, adapter.text_embedder, chunk)
    for mod_code, layer in ((AUDIO, adapter.audio_embedder), (VIDEO, adapter.video_embedder)):
        idx = torch.nonzero(mod_ids.eq(mod_code), as_tuple=False).reshape(-1)
        width = layer.in_features
        for offset in range(0, idx.numel(), chunk):
            batch_idx = idx[offset : offset + chunk]
            embedded[batch_idx] = layer(latents.index_select(0, batch_idx)[:, :width].float()).to(
                embedded.dtype
            )
    return embedded


def chunked_post_adapter(adapter, hidden, mod_ids, chunk=2048):
    from inference.model.magi2 import AUDIO, VIDEO, rms_norm

    projected = hidden.new_zeros((hidden.size(0), adapter.out_dim), dtype=torch.float32)
    heads = ((VIDEO, adapter.final_linear_video), (AUDIO, adapter.final_linear_audio))
    for mod_code, head in heads:
        idx = torch.nonzero(mod_ids.eq(mod_code), as_tuple=False).reshape(-1)
        weight_fp32 = head.weight.float()
        cols = head.out_features
        for offset in range(0, idx.numel(), chunk):
            batch_idx = idx[offset : offset + chunk]
            unit = rms_norm(hidden.index_select(0, batch_idx), None, [], 1e-6, torch.float32)
            projected[batch_idx, :cols] = F.linear(unit, weight_fp32)
            del unit
    return projected


def _slice_rank_shard(parallel_mod, text_id, x, text, coords, modality, time_features):
    lo, hi = parallel_mod.row_range(x.size(0))
    row_slice = slice(lo, hi)
    text_offset = int(torch.count_nonzero(modality[:lo].eq(text_id)).item())
    text_count = int(torch.count_nonzero(modality[row_slice].eq(text_id)).item())
    local_text = text[text_offset : text_offset + text_count]
    return (
        lo,
        x[row_slice],
        local_text,
        coords[row_slice],
        modality[row_slice],
        time_features[row_slice],
    )


def transformer_forward(self, x, text, coords, modality, time_features, valid):
    """Full 40-layer forward with chunked adapters, cross-layer fused mHC, sparse attn, and MagCache."""
    from inference.infra import parallel
    from inference.model.magi2 import TEXT, ForwardContext

    start, x, text, coords, modality, time_features = _slice_rank_shard(
        parallel, TEXT, x, text, coords, modality, time_features
    )
    book = getattr(self, "_shard_book", None)
    if book is not None:
        book.enter("pre")
    rope = self.pre_adapter.rope(coords)
    # Stable modality order is an invariant of ForwardContext. Reorder the
    # narrow inputs and outputs instead of cloning width 24576 twice.
    ctx = ForwardContext(modality, valid)
    ctx.sparse_plan = getattr(self, "_sparse_plan", None)
    ctx.consume_scratch = not torch.is_grad_enabled()
    ctx.fast_norm = getattr(self, "fast_norm", False)
    ctx.local_q_bf16 = getattr(self, "local_q_bf16", False)
    ctx.peer_qk = getattr(self, "peer_qk", False)
    sorted_modality = modality[ctx.perm]
    hidden = chunked_pre_adapter(self.pre_adapter, x[ctx.perm], text, sorted_modality)
    hidden[:, : time_features.shape[-1]] = time_features[ctx.perm].to(hidden.dtype)

    magcache = getattr(self, "_magcache", None)
    layers = self.block.layers
    n_layers = len(layers)
    if n_layers != 40:
        raise ValueError("Expected MAGI-2 40-layer DiT")
    s = hidden.view(len(hidden), 4, -1)

    # Run layer 0 (dense MLP, current attention policy).
    h0_snap = hidden.clone() if (magcache is not None and magcache.cfg.enabled) else None
    if book is not None:
        book.enter(0)
    p, r, inp = pre(layers[0].mhc_attn, s, ctx)
    out = layers[0].attention(inp, rope, ctx)
    del inp
    p, r, inp = post_and_pre(s, p, r, out, layers[0].mhc_mlp, ctx)
    del out
    out = layers[0].mlp(inp, ctx)
    del inp

    if magcache is not None and magcache.cfg.enabled:
        # Finish Layer 0 cleanly so we can compute exact post-Layer-0 probe
        post_mix(s, p, r, out)
        del out, p, r
        probe = h0_snap.neg_().add_(hidden)
        del h0_snap
        magcache.start = start
        skip, _rel, gv, ga = magcache.should_skip(probe, ctx.sizes)
        if skip:
            del probe
            magcache.apply_cached(hidden, ctx.sizes, gv, ga)
            # Run the last layer with its dense MLP and current attention plan
            if book is not None:
                book.enter(39)
            last = layers[-1]
            p, r, inp = pre(last.mhc_attn, s, ctx)
            out = last.attention(inp, rope, ctx)
            del inp
            p, r, inp = post_and_pre(s, p, r, out, last.mhc_mlp, ctx)
            del out
            out = last.mlp(inp, ctx)
            del inp
            post_mix(s, p, r, out)
            del out, p, r
        else:
            magcache.release_for_refresh(probe, ctx.sizes)
            # Snapshot() owns separate storage. The BF16 probe can become
            # the exact body reference immediately.
            h1_snap = probe.copy_(hidden) if magcache.need_residual() else None
            del probe
            if book is not None:
                book.enter(1)
            p, r, inp = pre(layers[1].mhc_attn, s, ctx)
            for i in range(1, n_layers - 1):
                ly = layers[i]
                out = ly.attention(inp, rope, ctx)
                del inp
                p, r, inp = post_and_pre(s, p, r, out, ly.mhc_mlp, ctx)
                del out
                out = ly.mlp(inp, ctx)
                del inp
                if i + 1 < n_layers - 1:
                    # The next layer's mHC is fused into the preceding boundary.
                    if book is not None:
                        book.enter(i + 1)
                    p, r, inp = post_and_pre(s, p, r, out, layers[i + 1].mhc_attn, ctx)
                    del out
                else:
                    post_mix(s, p, r, out)
                    del out, p, r
            # Update MagCache with Layers [1..38] residual delta
            body = h1_snap.neg_().add_(hidden) if h1_snap is not None else None
            magcache.update_cache(body, ctx.sizes)
            del body
            del h1_snap
            # Run the last layer
            if book is not None:
                book.enter(39)
            last = layers[-1]
            p, r, inp = pre(last.mhc_attn, s, ctx)
            out = last.attention(inp, rope, ctx)
            del inp
            p, r, inp = post_and_pre(s, p, r, out, last.mhc_mlp, ctx)
            del out
            out = last.mlp(inp, ctx)
            del inp
            post_mix(s, p, r, out)
            del out, p, r
    else:
        # Continuous fused boundary loop across all 40 layers.
        for i in range(1, n_layers):
            if book is not None:
                book.enter(i)
            ly = layers[i]
            p, r, inp = post_and_pre(s, p, r, out, ly.mhc_attn, ctx)
            del out
            out = ly.attention(inp, rope, ctx)
            del inp
            p, r, inp = post_and_pre(s, p, r, out, ly.mhc_mlp, ctx)
            del out
            out = ly.mlp(inp, ctx)
            del inp
        post_mix(s, p, r, out)
        del out, p, r

    if book is not None:
        book.enter("post")
    restored = chunked_post_adapter(self.post_adapter, hidden, sorted_modality)[ctx.inv_perm]
    return parallel.gather_rows(restored)


def dense(self, x, ctx):
    y = torch.empty_like(x)
    for sl, sz in slices(ctx.sizes):
        z = self.pre_norm(x[sl], sz)
        y[sl] = self.down_proj(sw(self.gate_up_proj(z, sz)), sz)
    return y


def moe(self, x, ctx):
    if not getattr(ctx, "fast_norm", False):
        return moe_v10(self, x, ctx)
    from magi2_gb10.runtime.pointwise import modality_rms_norm, paired_add

    z = modality_rms_norm(self.pre_norm, x, ctx.sizes, getattr(ctx, "consume_scratch", False))
    routed = self.merge_linear(self.moe_mlp(self.split_linear(z)))
    return paired_add(self, z, ctx.sizes, routed)


def moe_v10(self, x, ctx):
    z = x if getattr(ctx, "consume_scratch", False) else torch.empty_like(x)
    for sl, sz in slices(ctx.sizes):
        z[sl] = self.pre_norm(x[sl], sz)
    routed = self.merge_linear(self.moe_mlp(self.split_linear(z)))
    for sl, sz in slices(ctx.sizes):
        shared = self.shared_down_proj(sw(self.shared_gate_up_proj(z[sl])))
        specific = self.modality_down_proj(sw(self.modality_gate_up_proj(z[sl], sz)), sz)
        routed[sl].add_(shared + specific)
    return routed


def attention(self, x, rope, ctx):
    from inference.infra import parallel
    from inference.model import magi2 as m

    rows, H, G, D = len(x), self.num_heads_q, self.num_heads_kv, self.head_dim
    plan: Optional[SparsePlan] = getattr(ctx, "sparse_plan", None)
    if plan is not None:
        plan.layer_index = self.layer_index
    kind = "dense_bf16" if plan is None else plan.kind()
    fused = policy().fuse_qk
    if (
        kind == "dense_bf16"
        and fused
        and getattr(ctx, "local_q_bf16", False)
        and getattr(ctx, "fast_norm", False)
        and (H, G, D) == (64, 8, 128)
    ):
        from magi2_gb10.runtime.local_q import local_bf16_attention

        return local_bf16_attention(self, x, rope, ctx)

    if getattr(ctx, "fast_norm", False):
        from magi2_gb10.runtime.pointwise import attention_inputs

        z, gate = attention_inputs(self, x, ctx)
    else:
        # Chunked pre_norm + linear_g to eliminate multi-GiB FP32 activation spikes
        z = x if getattr(ctx, "consume_scratch", False) else torch.empty_like(x)
        gate = torch.empty((rows, H), dtype=torch.float32, device=x.device)
        for sl, sz in slices(ctx.sizes, 2048):
            ns = self.pre_norm(x[sl], sz)
            z[sl] = ns
            gate[sl] = self.linear_g(ns.float(), sz).sigmoid()
            del ns
    use_peer = fused and getattr(ctx, "peer_qk", False)
    if fused:
        from magi2_gb10.runtime.qk96 import pack

        h, g = H // 4, G // 4
        packed = pack(self, self.linear_qkv(z, ctx.sizes), ctx, rope, peer=use_peer)
        del z
    else:
        qkv_proj = self.linear_qkv(z, ctx.sizes)
        q_raw, k_raw, v_raw = torch.split(qkv_proj, (self.q_size, self.kv_size, self.kv_size), dim=-1)
        del qkv_proj
        q_normed = self.q_norm(q_raw.view(rows, H, D), ctx.sizes).index_select(0, ctx.inv_perm)
        k_normed = self.k_norm(k_raw.view(rows, G, D), ctx.sizes).index_select(0, ctx.inv_perm)
        q = m.apply_rope(q_normed, rope)
        k = m.apply_rope(k_normed, rope)
        v = v_raw.view(rows, G, D).index_select(0, ctx.inv_perm)
        del q_raw, k_raw, v_raw, q_normed, k_normed, z
        h, g = H // 4, G // 4
        packed = torch.cat((q.view(rows, 4, h, D), k.view(rows, 4, g, D), v.view(rows, 4, g, D)), dim=2)
        del q, k, v
    all_heads = (
        parallel.seq_to_head(packed, peer=True)
        if use_peer
        else parallel.seq_to_head(packed.flatten(1, 2))
    )
    del packed
    q, k, v = all_heads[: ctx.valid].split([h, g, g], 1)
    # Ulysses returns strided views with contiguous head dimensions.
    # Keep those views, as in the baseline. Padding copies only K/V if needed.
    del all_heads
    sinks = self.sinks.chunk(4)[parallel.rank()]
    y = sparse.sparse_attention_with_sinks(q, k, v, sinks, plan, D**-0.5)
    del q, k, v
    if len(y) < rows * 4:
        y = F.pad(y, (0, 0, 0, 0, 0, rows * 4 - len(y)))
    if len(y) != rows * 4:
        raise ValueError("Incorrect Ulysses output length")
    out = parallel.head_to_seq(y, peer=use_peer) if use_peer else parallel.head_to_seq(y)
    del y
    if fused:
        from magi2_gb10.runtime.qk96 import gate as apply_gate

        return self.linear_proj(apply_gate(out, gate, ctx, peer=use_peer).flatten(1), ctx.sizes)
    z = torch.empty_like(out)
    for i in range(0, rows, 4096):
        sl = slice(i, i + 4096)
        z[sl] = out[ctx.perm[sl]].float() * gate[sl, :, None]
    return self.linear_proj(z.flatten(1), ctx.sizes)
