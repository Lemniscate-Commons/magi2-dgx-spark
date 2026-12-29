#!/usr/bin/env python3
"""Exact Single-Layer MAGI-2 Layer 02 End-to-End Forward Parity & SM121 Hardware Verification.

Run on the raw layer owner only after GPU release. Uses official SandAI-org/MAGI-2 `inference/model/magi2.py` TransformerLayer(layer_idx=2):
  - mHC 4-stream HyperConnection (20-iter Sinkhorn, FP32)
  - GQA Attention (64Q / 8KV, head_dim=128, QK-Norm FP32, multimodal RoPE, attention sinks FP32, sigmoid linear_g gate FP32)
  - MoELayer:
      * modality-aware Pre-Norm (FP32, 3 modalities: VIDEO/AUDIO/TEXT)
      * split_linear [6144->8192] -> MultiHeadMoE (16 heads x 256 experts = 4096 experts, sigmoid router + expert_bias FP32,
        top_k=8, route_scale=5.16, clamped swiglu7_pair) -> merge_linear [8192->6144]
      * shared expert (shared_gate_up_proj -> swiglu7 -> shared_down_proj)
      * modality-specific expert (3-way GroupedLinear modality_gate_up_proj -> swiglu7 -> modality_down_proj)

Compares four paths on identical synthetic multi-modal inputs (VIDEO + AUDIO + TEXT, heavy-tailed + normal):
  0. Reference: Exact BF16 / FP32 official weights (model-00004-of-00041.safetensors)
  1. W4A16/W8A16: Dequantized weights from our CPU-packed quant_46/layer_02 safetensors (isolates weight quant loss)
  2. SM121 Hardware W4A4/W8A8: Live Blackwell Tensor Core execution (`comfy_kitchen.scaled_mm_mxfp8` +
     `comfy_kitchen.backends.cuda.scaled_mm_nvfp4`) directly consuming our CPU-packed disk tensors!
  3. Default runtime W4A16 experts with hardware MXFP8 dense.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import struct
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

LAYER_IDX = 2
PREFIX = f"block.layers.{LAYER_IDX}."
NUM_STREAMS = 4
HIDDEN = 6144
HEAD_DIM = 128
NUM_Q = 64
NUM_KV = 8
MOE_HEADS = 16
MOE_EXPERTS = 256
MOE_TOP_K = 8
MOE_ROUTE_SCALE = 5.16
MOE_D_HEAD = 512
MOE_D_EXPERT = 2048
NUM_MODALITY = 3
WORLD_SIZE = 4

E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def byte_errors(a, b):
    x, y = (t.contiguous().view(torch.uint8).flatten() for t in (a, b))
    if x.shape != y.shape:
        raise ValueError("byte length mismatch")
    return int((x != y).sum())


def geometry(device, empty_audio=False):
    from magi2_gb10.runtime.attention_backend import install

    install()
    from inference.model.magi2 import FourierRope
    from inference.pipeline.data_proxy import DataProxyConfig, References, Sequence

    audio = 0 if empty_audio else 64
    seq = Sequence(
        DataProxyConfig(),
        grid=(4, 8, 12),
        fps=12.5,
        stride=4,
        audio_len=audio,
        text=torch.zeros(116 - audio, 5120, device=device),
        refs=References(),
        device=device,
    )
    idx = torch.randperm(500, generator=torch.Generator().manual_seed(71)).to(device)
    mod = torch.cat((seq.modality[idx], idx.new_full((12,), 2)))
    coords = torch.cat((seq.coords[idx], seq.coords[:1].expand(12, -1)))
    rope = FourierRope(96, True).to(device)(coords)
    sizes = []
    order = []
    for i, m in enumerate(mod.chunk(4)):
        sizes.extend(torch.bincount(m, minlength=3).tolist())
        order.append(m.argsort(stable=True) + i * 128)
    perm = torch.cat(order)
    return rope, perm, perm.argsort(), sizes


def fadvise_dontneed(path: pathlib.Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except Exception:
        pass


def pread_bf16_slice(path: pathlib.Path, key: str, e_lo: int, e_hi: int) -> torch.Tensor:
    """Zero-bloat direct pread of [e_lo:e_hi, ...] from a safetensors BF16 tensor (avoids Rust PySafeSlice overhead)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        if hdr_len > 16000000:
            raise ValueError("invalid header")
        hdr = json.loads(os.pread(fd, hdr_len, 8))
        info = hdr[key]
        assert info["dtype"] == "BF16", f"expected BF16 for {key}, got {info['dtype']}"
        shape = info["shape"]
        lo, hi = info["data_offsets"]
        shapes = {"W_gate_up": [4096, 4096, 512], "W_down": [4096, 512, 2048]}
        if (
            info["dtype"] != "BF16"
            or shape != shapes[key.rsplit(".", 1)[-1]]
            or not 0 <= e_lo < e_hi <= shape[0]
            or lo < 0
            or hi - lo != 2 * math.prod(shape)
            or hi + 8 + hdr_len > os.fstat(fd).st_size
        ):
            raise ValueError("invalid expert tensor or range")
        row_bytes = (hi - lo) // shape[0]
        total_bytes = (e_hi - e_lo) * row_bytes
        buf = bytearray(total_bytes)
        mv = memoryview(buf)
        base_off = 8 + hdr_len + lo + e_lo * row_bytes
        pos = 0
        chunk = 64 * 1024 * 1024
        while pos < total_bytes:
            n = min(chunk, total_bytes - pos)
            b = os.pread(fd, n, base_off + pos)
            if not b:
                raise EOFError(f"{key} short read at {base_off + pos}")
            mv[pos : pos + len(b)] = b
            pos += len(b)
        return torch.frombuffer(buf, dtype=torch.bfloat16).view(e_hi - e_lo, *shape[1:])
    finally:
        os.close(fd)


def metrics_fp64(ref: torch.Tensor, test: torch.Tensor) -> dict:
    if not torch.isfinite(ref).all() or not torch.isfinite(test).all():
        raise ValueError("nonfinite metric inputs")
    a = ref.detach().cpu().to(torch.float64).reshape(-1)
    b = test.detach().cpu().to(torch.float64).reshape(-1)
    diff = a - b
    dot = float(torch.dot(a, b))
    na = float(a.norm())
    nb = float(b.norm())
    nd = float(diff.norm())
    cos = dot / max(na * nb, 1e-12)
    rel_l2 = nd / max(na, 1e-12)
    snr_db = 20.0 * float(torch.log10(torch.tensor(max(na, 1e-12) / max(nd, 1e-12))))
    max_abs = float(diff.abs().max())
    return {
        "cos": round(cos, 6),
        "snr_db": round(snr_db, 2),
        "rel_l2_pct": round(rel_l2 * 100.0, 3),
        "max_abs": round(max_abs, 5),
        "ref_rms": round(float(a.pow(2).mean().sqrt()), 5),
    }


def unswizzle_128x4(swizzled: torch.Tensor) -> torch.Tensor:
    m, g = swizzled.shape
    return swizzled.reshape(m // 128, g // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(m, g)


def dequant_mxfp8(q: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    m, k = q.shape
    exp_i = unswizzle_128x4(s_u8).to(torch.int32)
    scale = (exp_i << 23).view(torch.float32)
    scale = torch.where(exp_i == 0, torch.zeros_like(scale), scale)
    return (q.float().reshape(m, k // 32, 32) * scale.unsqueeze(-1)).reshape(m, k).to(torch.bfloat16)


def dequant_nvfp4_one(
    q: torch.Tensor, s_swiz: torch.Tensor, g: torch.Tensor, lut: torch.Tensor | None = None
) -> torch.Tensor:
    if lut is None:
        lut = E2M1_LUT.to(q.device)
    n, k2 = q.shape
    k = k2 * 2
    high = ((q >> 4) & 0xF).to(torch.int64)
    low = (q & 0xF).to(torch.int64)
    code = torch.stack((high, low), dim=-1).reshape(n, k // 16, 16)
    mag = lut[code & 7]
    sgn = torch.where((code & 8) != 0, -1.0, 1.0)
    s_un = unswizzle_128x4(s_swiz).float()
    return (sgn * mag * (s_un * g.float()).unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)


def dequant_nvfp4_batch(
    q: torch.Tensor, s_swiz: torch.Tensor, g: torch.Tensor, lut: torch.Tensor
) -> torch.Tensor:
    """Vectorized GPU dequant of [B, N, K//2] NVFP4 -> [B, N, K] BF16 in chunks of 128 experts."""
    B, N, K2 = q.shape
    K = K2 * 2
    out = torch.empty((B, N, K), dtype=torch.bfloat16, device=q.device)
    step = 8
    for off in range(0, B, step):
        qb = q[off : off + step]
        sb = s_swiz[off : off + step]
        gb = g[off : off + step]
        b = qb.shape[0]
        high = ((qb >> 4) & 0xF).to(torch.int64)
        low = (qb & 0xF).to(torch.int64)
        code = torch.stack((high, low), dim=-1).reshape(b, N, K // 16, 16)
        mag = lut[code & 7]
        sgn = torch.where((code & 8) != 0, -1.0, 1.0)
        s_un = (
            sb.reshape(b, N // 128, K // 64, 32, 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .contiguous()
            .reshape(b, N, K // 16)
            .float()
        )
        out[off : off + step] = (
            (sgn * mag * (s_un * gb[:, None, None].float()).unsqueeze(-1)).reshape(b, N, K).to(torch.bfloat16)
        )
    return out


from magi2_gb10.runtime.precision import sm121_mxfp8_linear


def sm121_nvfp4_linear(
    x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, w_g: torch.Tensor
) -> torch.Tensor:
    """Live Blackwell SM121 NVFP4 GEMM consuming our CPU-packed 4/6 NVFP4 expert weights."""
    x2d = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
    m = x2d.shape[0]
    peak = x2d.abs().amax().float()
    ax_g = (peak / 2688.0).clamp_min(1e-12).reshape(())
    from comfy_kitchen.backends import cuda as ck_cuda

    qx, sx = ck_cuda.quantize_nvfp4(x2d, ax_g, pad_16x=bool(m % 16))
    wg = w_g.reshape(())
    alpha = ax_g * wg
    out = ck_cuda.scaled_mm_nvfp4(
        qx, w_q, ax_g, wg, sx, w_s, bias=None, out_dtype=torch.bfloat16, alpha=alpha
    )
    return out[:m, : w_q.shape[0]]


# Delegate reference math to the separately installed upstream implementation.
from magi2_gb10.paths import SOURCE
from magi2_gb10.runtime.attention_backend import install

install()
from types import SimpleNamespace
from inference.model.magi2 import (
    HyperConnection,
    MultiHeadMoE,
    apply_rope,
    rms_norm as upstream_norm,
    swiglu7,
    swiglu7_pair,
)


def rms_norm(x, weight, sizes, eps, out_dtype):
    # A gathered sequence may contain several rank-local modality triplets.
    if weight is not None and len(sizes) > NUM_MODALITY and weight.numel() > x.size(-1):
        weight = weight.reshape(NUM_MODALITY, -1).repeat(len(sizes) // NUM_MODALITY, 1)
    return upstream_norm(x, weight, sizes, eps, out_dtype)


def attention_with_sinks_exact(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int
) -> torch.Tensor:
    """Mathematically exact GQA + attention sinks (FP32 softmax) matching flash_attn_func + sigmoid(lse - sinks)."""
    S, H, D = q.shape
    G = k.shape[1]
    rep = H // G
    qv = q[:valid].float().permute(1, 0, 2)  # [H, V, D]
    kv = k[:valid].float().repeat_interleave(rep, dim=1).permute(1, 0, 2)  # [H, V, D]
    vv = v[:valid].float().repeat_interleave(rep, dim=1).permute(1, 0, 2)  # [H, V, D]
    logits = torch.bmm(qv, kv.transpose(1, 2)) * (D**-0.5)  # [H, V, V]
    sink_col = sinks.float().view(H, 1, 1).expand(H, valid, 1)
    probs = torch.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :valid]
    out_v = torch.bmm(probs, vv).permute(1, 0, 2).to(q.dtype)  # [V, H, D]
    if valid < S:
        return torch.cat([out_v, out_v.new_zeros(S - valid, H, D)], dim=0)
    return out_v


mhc_post = HyperConnection.post


def mhc_pre(s, proj_w, bias):
    # Bind raw checkpoint tensors without allocating a second projection.
    adapter = SimpleNamespace(
        n=NUM_STREAMS,
        EPS=HyperConnection.EPS,
        SINKHORN_ITERS=HyperConnection.SINKHORN_ITERS,
        proj=lambda rows, sizes: F.linear(rows, proj_w.float()),
        bias=bias.float(),
    )
    return HyperConnection.pre(adapter, s, SimpleNamespace(sizes=[]))


def route_heads(x_heads, router_w, expert_bias, head_start, lH):
    adapter = SimpleNamespace(
        local_heads=lH,
        num_experts=MOE_EXPERTS,
        d_head=MOE_D_HEAD,
        head_start=head_start,
        top_k=MOE_TOP_K,
        route_scale=MOE_ROUTE_SCALE,
        router=SimpleNamespace(weight=router_w, expert_bias=expert_bias.float()),
    )
    return MultiHeadMoE._route(adapter, x_heads)


def grouped_linear_apply(x: torch.Tensor, sizes: list[int], fn_per_mod):
    out_chunks = []
    for i, rows in enumerate(x.split(sizes)):
        if rows.shape[0] > 0:
            out_chunks.append(fn_per_mod(i % 3, rows))
    return torch.cat(out_chunks, dim=0)


@torch.inference_mode()
def run_bf16_reference(
    shard_path: pathlib.Path, x_in: torch.Tensor, rope: torch.Tensor, perm, inv_perm, sizes, valid, device
):
    out = {}
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:

        def load(name):
            x = f.get_tensor(PREFIX + name)
            native = any(n in name for n in ("norm", "router", "mhc_", "linear_g.", "sinks"))
            if x.dtype != (torch.float32 if native else torch.bfloat16):
                raise ValueError(name)
            return x.to(device)

        s = x_in.view(x_in.shape[0], NUM_STREAMS, HIDDEN)
        # 1. mHC Attn pre
        h_post, h_res, inp = mhc_pre(s, load("mhc_attn.proj.weight"), load("mhc_attn.bias"))
        # 2. Attention
        ax = rms_norm(inp, load("attention.pre_norm.weight"), sizes, 1e-6, torch.bfloat16)
        g = F.linear(ax.float(), load("attention.linear_g.weight").float())
        qkv = F.linear(ax, load("attention.linear_qkv.weight"))
        q, k, v = qkv.split([NUM_Q * HEAD_DIM, NUM_KV * HEAD_DIM, NUM_KV * HEAD_DIM], dim=1)
        rows = ax.shape[0]
        q = apply_rope(
            rms_norm(
                q.reshape(rows, NUM_Q, HEAD_DIM), load("attention.q_norm.weight"), sizes, 1e-6, torch.float32
            )[inv_perm],
            rope,
        )
        k = apply_rope(
            rms_norm(
                k.reshape(rows, NUM_KV, HEAD_DIM), load("attention.k_norm.weight"), sizes, 1e-6, torch.float32
            )[inv_perm],
            rope,
        )
        v = v.reshape(rows, NUM_KV, HEAD_DIM)[inv_perm]
        attn_core = attention_with_sinks_exact(q, k, v, load("attention.sinks"), valid)
        gate = torch.sigmoid(g).view(rows, NUM_Q)
        attn_gated = (attn_core[perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
        attn_out = F.linear(attn_gated, load("attention.linear_proj.weight"))
        out["attn_out"] = attn_out.cpu()

        s = mhc_post(s, attn_out, h_post, h_res)
        # 3. mHC MLP pre
        h_post_m, h_res_m, inp_m = mhc_pre(s, load("mhc_mlp.proj.weight"), load("mhc_mlp.bias"))
        mx = rms_norm(inp_m, load("mlp.pre_norm.weight"), sizes, 1e-6, torch.bfloat16)
        out["mlp_in"] = mx.cpu()

        # Shared expert
        sh_gu = F.linear(mx, load("mlp.shared_gate_up_proj.weight"))
        shared_out = F.linear(swiglu7(sh_gu).to(torch.bfloat16), load("mlp.shared_down_proj.weight"))
        out["shared_out"] = shared_out.cpu()

        # Modality expert (3-way GroupedLinear)
        w_mgu = load("mlp.modality_gate_up_proj.weight").view(NUM_MODALITY, 4096, HIDDEN)
        w_mdn = load("mlp.modality_down_proj.weight").view(NUM_MODALITY, HIDDEN, 2048)
        mod_gu = grouped_linear_apply(mx, sizes, lambda i, r: F.linear(r, w_mgu[i]))
        mod_act = swiglu7(mod_gu).to(torch.bfloat16)
        mod_out = grouped_linear_apply(mod_act, sizes, lambda i, r: F.linear(r, w_mdn[i]))
        out["modality_out"] = mod_out.cpu()
        w_mgu = w_mdn = None
        del sh_gu, mod_gu, mod_act

        # Routed MoE (stream 1 EP rank = 4 heads = 1024 experts = 6.44 GB BF16 at a time!)
        split_out = F.linear(mx, load("mlp.split_linear.weight"))
        out["split_out"] = split_out.cpu()
        heads_all = split_out.view(rows, MOE_HEADS, MOE_D_HEAD)
        router_w = load("mlp.moe_mlp.router.weight")
        expert_bias = load("mlp.moe_mlp.router.expert_bias")

        moe_heads_out = torch.zeros(rows, MOE_HEADS, MOE_D_HEAD, dtype=torch.bfloat16, device=device)
        all_ids = []
        per_rank_h = MOE_HEADS // WORLD_SIZE
        per_rank_e = per_rank_h * MOE_EXPERTS
        t_rank0_ms = None

        for r in range(WORLD_SIZE):
            t_r0 = time.perf_counter()
            h_start = r * per_rank_h
            e_lo, e_hi = r * per_rank_e, (r + 1) * per_rank_e
            w_gu_r = pread_bf16_slice(shard_path, PREFIX + "mlp.moe_mlp.W_gate_up", e_lo, e_hi).to(device)
            w_dn_r = pread_bf16_slice(shard_path, PREFIX + "mlp.moe_mlp.W_down", e_lo, e_hi).to(device)
            x_r = heads_all[:, h_start : h_start + per_rank_h]
            probs, ids = route_heads(x_r, router_w, expert_bias, h_start, per_rank_h)
            all_ids.append(ids.cpu())

            def _run_rank_bf16():
                acc = torch.zeros(rows, per_rank_h, MOE_D_HEAD, dtype=torch.float32, device=device)
                for h in range(per_rank_h):
                    flat = ids[h].flatten()
                    order = torch.argsort(flat, stable=True)
                    tokens = order // MOE_TOP_K
                    weights = probs[h].flatten()[order]
                    inputs = x_r[:, h].index_select(0, tokens)
                    outputs = torch.empty_like(inputs)
                    start = 0
                    counts = torch.bincount(flat, minlength=MOE_EXPERTS).tolist()
                    for e, n in enumerate(counts):
                        if n:
                            idx = h * MOE_EXPERTS + e
                            r_in = inputs[start : start + n]
                            gu = F.linear(r_in, w_gu_r[idx])
                            hid = swiglu7_pair(gu[:, :MOE_D_EXPERT], gu[:, MOE_D_EXPERT:]).to(torch.bfloat16)
                            outputs[start : start + n] = F.linear(hid, w_dn_r[idx])
                            start += n
                    acc[:, h].index_add_(0, tokens, outputs.float() * weights[:, None])
                return acc.to(torch.bfloat16)

            if r == 0:
                _ = _run_rank_bf16()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                res_r = _run_rank_bf16()
                torch.cuda.synchronize()
                t_rank0_ms = (time.perf_counter() - t0) * 1000.0
            else:
                res_r = _run_rank_bf16()
            moe_heads_out[:, h_start : h_start + per_rank_h] = res_r
            print(f"  [bf16_ref] rank {r}/3 done in {time.perf_counter() - t_r0:.2f}s", flush=True)
            w_gu_r = w_dn_r = None
            del res_r
            torch.cuda.empty_cache()

        out["router_ids"] = torch.cat(all_ids, dim=0)
        out["moe_heads_out"] = moe_heads_out.cpu()
        routed_out = F.linear(moe_heads_out.reshape(rows, -1), load("mlp.merge_linear.weight"))
        out["routed_out"] = routed_out.cpu()
        mlp_total = routed_out + (shared_out + mod_out)
        out["mlp_total"] = mlp_total.cpu()
        s_final = mhc_post(s, mlp_total, h_post_m, h_res_m).reshape(rows, -1)
        out["layer_out"] = s_final.cpu()
        out["bf16_rank0_moe_ms"] = round(t_rank0_ms, 3)

    fadvise_dontneed(shard_path)
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def run_quantized(
    layer_dir: pathlib.Path,
    mode: str,
    x_in: torch.Tensor,
    rope: torch.Tensor,
    perm,
    inv_perm,
    sizes,
    valid,
    device,
    split_dtype,
):
    """Keep the expert execution mode independent of the dense path."""
    assert mode in ("w4a16_dequant", "sm121_hw_w4a4_w8a8", "runtime_w4a16")
    hw = mode == "sm121_hw_w4a4_w8a8"
    out = {}
    shared_path = layer_dir / "shared_dense_mxfp8.safetensors"
    with safe_open(str(shared_path), framework="pt", device="cpu") as sf:

        def load(name):
            x = sf.get_tensor(PREFIX + name)
            if ".mxfp8_" not in name and x.dtype != torch.float32:
                raise ValueError(name)
            return x.to(device)

        def dense_lin(x, name):
            wq = load(name + ".mxfp8_weight")
            ws = load(name + ".mxfp8_scales")
            if mode != "w4a16_dequant":
                return sm121_mxfp8_linear(x, wq, ws)
            return F.linear(x, dequant_mxfp8(wq, ws))

        def grouped_dense_lin(x, name, mod_out_dim):
            wq = load(name + ".mxfp8_weight")
            ws = load(name + ".mxfp8_scales")

            # Each modality slice is an exact multiple of 128 rows (4096 / 6144) -> valid 128x4 swizzled tiles!
            def _apply(i, r):
                lo, hi = i * mod_out_dim, (i + 1) * mod_out_dim
                wqi = wq[lo:hi].contiguous()
                wsi = ws[lo:hi].contiguous()
                if mode != "w4a16_dequant":
                    return sm121_mxfp8_linear(r, wqi, wsi)
                return F.linear(r, dequant_mxfp8(wqi, wsi))

            return grouped_linear_apply(x, sizes, _apply)

        s = x_in.view(x_in.shape[0], NUM_STREAMS, HIDDEN)
        rows = x_in.shape[0]
        # 1. mHC Attn pre
        h_post, h_res, inp = mhc_pre(s, load("mhc_attn.proj.weight"), load("mhc_attn.bias"))
        # 2. Attention
        ax = rms_norm(inp, load("attention.pre_norm.weight"), sizes, 1e-6, torch.bfloat16)
        g = F.linear(ax.float(), load("attention.linear_g.weight").float())
        qkv = dense_lin(ax, "attention.linear_qkv.weight")
        q, k, v = qkv.split([NUM_Q * HEAD_DIM, NUM_KV * HEAD_DIM, NUM_KV * HEAD_DIM], dim=1)
        q = apply_rope(
            rms_norm(
                q.reshape(rows, NUM_Q, HEAD_DIM), load("attention.q_norm.weight"), sizes, 1e-6, torch.float32
            )[inv_perm],
            rope,
        )
        k = apply_rope(
            rms_norm(
                k.reshape(rows, NUM_KV, HEAD_DIM), load("attention.k_norm.weight"), sizes, 1e-6, torch.float32
            )[inv_perm],
            rope,
        )
        v = v.reshape(rows, NUM_KV, HEAD_DIM)[inv_perm]
        attn_core = attention_with_sinks_exact(q, k, v, load("attention.sinks"), valid)
        if mode == "runtime_w4a16":
            from magi2_gb10.runtime.attention_backend import flash

            args = [t[None, :valid] for t in (q, k, v)]
            torch.cuda.synchronize()
            begin_flash = time.perf_counter()
            y, lse, _ = flash(*args, softmax_scale=HEAD_DIM**-0.5, return_attn_probs=True)
            torch.cuda.synchronize()
            out["flash_ms"] = (time.perf_counter() - begin_flash) * 1000
            logits = torch.bmm(
                q[:valid].float().transpose(0, 1),
                k[:valid].float().repeat_interleave(NUM_Q // NUM_KV, 1).permute(1, 2, 0),
            )
            expected = (logits * HEAD_DIM**-0.5).logsumexp(-1)
            torch.testing.assert_close(lse[0], expected, atol=0.002, rtol=0.0005)
            out["lse_max_error"] = (lse[0] - expected).abs().max().item()
            actual = (y[0].float() * torch.sigmoid(lse[0].T - load("attention.sinks").float())[..., None]).to(
                q.dtype
            )
            if not torch.isfinite(actual).all():
                raise ValueError("nonfinite flash output")
            out["flash_parity"] = metrics_fp64(attn_core[:valid], actual)
            attn_core[:valid] = actual
        gate = torch.sigmoid(g).view(rows, NUM_Q)
        attn_gated = (attn_core[perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
        attn_out = dense_lin(attn_gated, "attention.linear_proj.weight")
        out["attn_out"] = attn_out.cpu()

        s = mhc_post(s, attn_out, h_post, h_res)
        # 3. mHC MLP pre
        h_post_m, h_res_m, inp_m = mhc_pre(s, load("mhc_mlp.proj.weight"), load("mhc_mlp.bias"))
        mx = rms_norm(inp_m, load("mlp.pre_norm.weight"), sizes, 1e-6, torch.bfloat16)

        # Shared expert
        sh_gu = dense_lin(mx, "mlp.shared_gate_up_proj.weight")
        shared_out = dense_lin(swiglu7(sh_gu).to(torch.bfloat16), "mlp.shared_down_proj.weight")
        out["shared_out"] = shared_out.cpu()

        # Modality expert
        mod_gu = grouped_dense_lin(mx, "mlp.modality_gate_up_proj.weight", 4096)
        mod_act = swiglu7(mod_gu).to(torch.bfloat16)
        mod_out = grouped_dense_lin(mod_act, "mlp.modality_down_proj.weight", HIDDEN)
        out["modality_out"] = mod_out.cpu()

        # Routed MoE (load 1 EP rank = 1.81 GB at a time!)
        if split_dtype == "bf16":
            with safe_open(layer_dir / "split_linear_bf16.safetensors", framework="pt") as bf:
                w = bf.get_tensor(PREFIX + "mlp.split_linear.weight")
                if w.dtype != torch.bfloat16 or w.shape != (8192, 6144):
                    raise ValueError("split")
                split_out = F.linear(mx, w.to(device))
        else:
            split_out = dense_lin(mx, "mlp.split_linear.weight")
        out["split_out"] = split_out.cpu()
        heads_all = split_out.view(rows, MOE_HEADS, MOE_D_HEAD)
        router_w = load("mlp.moe_mlp.router.weight")
        expert_bias = load("mlp.moe_mlp.router.expert_bias")

        moe_heads_out = torch.zeros(rows, MOE_HEADS, MOE_D_HEAD, dtype=torch.bfloat16, device=device)
        all_ids = []
        per_rank_h = MOE_HEADS // WORLD_SIZE
        t_rank0_ms = None
        gu_p = PREFIX + "mlp.moe_mlp.W_gate_up"
        dn_p = PREFIX + "mlp.moe_mlp.W_down"

        for r in range(WORLD_SIZE):
            t_r0 = time.perf_counter()
            h_start = r * per_rank_h
            rp = layer_dir / f"rank{r}_moe_nvfp4.safetensors"
            with safe_open(str(rp), framework="pt", device="cpu") as rf:
                gu_q = rf.get_tensor(gu_p + ".nvfp4_weight").to(device)
                gu_s = rf.get_tensor(gu_p + ".nvfp4_scales").to(device)
                gu_g = rf.get_tensor(gu_p + ".nvfp4_global_scale").to(device)
                dn_q = rf.get_tensor(dn_p + ".nvfp4_weight").to(device)
                dn_s = rf.get_tensor(dn_p + ".nvfp4_scales").to(device)
                dn_g = rf.get_tensor(dn_p + ".nvfp4_global_scale").to(device)

            lut_gpu = E2M1_LUT.to(device)
            gu_dq = None if hw else dequant_nvfp4_batch(gu_q, gu_s, gu_g, lut_gpu)
            dn_dq = None if hw else dequant_nvfp4_batch(dn_q, dn_s, dn_g, lut_gpu)

            x_r = heads_all[:, h_start : h_start + per_rank_h]
            probs, ids = route_heads(x_r, router_w, expert_bias, h_start, per_rank_h)
            all_ids.append(ids.cpu())

            def _run_rank_q():
                acc = torch.zeros(rows, per_rank_h, MOE_D_HEAD, dtype=torch.float32, device=device)
                for h in range(per_rank_h):
                    flat = ids[h].flatten()
                    order = torch.argsort(flat, stable=True)
                    tokens = order // MOE_TOP_K
                    weights = probs[h].flatten()[order]
                    inputs = x_r[:, h].index_select(0, tokens)
                    outputs = torch.empty_like(inputs)
                    start = 0
                    counts = torch.bincount(flat, minlength=MOE_EXPERTS).tolist()
                    for e, n in enumerate(counts):
                        if n:
                            idx = h * MOE_EXPERTS + e
                            r_in = inputs[start : start + n]
                            if hw:
                                gu = sm121_nvfp4_linear(r_in, gu_q[idx], gu_s[idx], gu_g[idx])
                                hid = swiglu7_pair(gu[:, :MOE_D_EXPERT], gu[:, MOE_D_EXPERT:]).to(
                                    torch.bfloat16
                                )
                                outputs[start : start + n] = sm121_nvfp4_linear(
                                    hid, dn_q[idx], dn_s[idx], dn_g[idx]
                                )
                            else:
                                gu = F.linear(r_in, gu_dq[idx])
                                hid = swiglu7_pair(gu[:, :MOE_D_EXPERT], gu[:, MOE_D_EXPERT:]).to(
                                    torch.bfloat16
                                )
                                outputs[start : start + n] = F.linear(hid, dn_dq[idx])
                            start += n
                    acc[:, h].index_add_(0, tokens, outputs.float() * weights[:, None])
                return acc.to(torch.bfloat16)

            if r == 0 and hw:
                _ = _run_rank_q()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                res_r = _run_rank_q()
                torch.cuda.synchronize()
                t_rank0_ms = (time.perf_counter() - t0) * 1000.0
            else:
                res_r = _run_rank_q()
            moe_heads_out[:, h_start : h_start + per_rank_h] = res_r
            print(f"  [{mode}] rank {r}/3 done in {time.perf_counter() - t_r0:.2f}s", flush=True)
            gu_q = gu_s = gu_g = dn_q = dn_s = dn_g = gu_dq = dn_dq = None
            del res_r
            torch.cuda.empty_cache()

        out["router_ids"] = torch.cat(all_ids, dim=0)
        out["moe_heads_out"] = moe_heads_out.cpu()
        routed_out = dense_lin(moe_heads_out.reshape(rows, -1), "mlp.merge_linear.weight")
        out["routed_out"] = routed_out.cpu()
        mlp_total = routed_out + (shared_out + mod_out)
        out["mlp_total"] = mlp_total.cpu()
        s_final = mhc_post(s, mlp_total, h_post_m, h_res_m).reshape(rows, -1)
        out["layer_out"] = s_final.cpu()
        if t_rank0_ms is not None:
            out["hw_rank0_moe_ms"] = round(t_rank0_ms, 3)

    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def main():
    import comfy_kitchen as ck

    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dtype", choices=["bf16", "mxfp8"], default="bf16")
    ap.add_argument("--empty-audio", action="store_true")
    ap.add_argument("--flashinfer-probe", action="store_true")
    ap.add_argument("--root", type=pathlib.Path, default=SOURCE)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    root = args.root
    from magi2_gb10.runtime.flashinfer_magi import probe

    swap = probe(device) if args.flashinfer_probe else None
    shard_path = root / "base" / "model-00004-of-00041.safetensors"
    layer_dir = root / "quant_46" / "layer_02"
    assert shard_path.exists() and (layer_dir / "manifest.json").exists()

    # 1. Exact ABI / bit-compatibility unit test of our CPU-packed MXFP8 & NVFP4 vs live comfy_kitchen CUDA!
    with (
        safe_open(str(shard_path), framework="pt", device="cpu") as f,
        safe_open(str(layer_dir / "shared_dense_mxfp8.safetensors"), framework="pt", device="cpu") as sf,
    ):
        w_bf16 = f.get_tensor(PREFIX + "attention.linear_proj.weight").to(device)
        wq_cpu = sf.get_tensor(PREFIX + "attention.linear_proj.weight.mxfp8_weight").to(device)
        ws_cpu = sf.get_tensor(PREFIX + "attention.linear_proj.weight.mxfp8_scales").to(device)
        wq_ck, ws_ck = ck.quantize_mxfp8(w_bf16, pad_32x=True)
        fp8_match = float((wq_cpu.view(torch.uint8) == wq_ck.view(torch.uint8)).float().mean().item() * 100.0)
        e8m0_match = float(
            (ws_cpu.reshape(-1) == ws_ck.view(torch.uint8).reshape(-1)).float().mean().item() * 100.0
        )
        torch.manual_seed(7)
        tx = torch.randn(128, 8192, device=device, dtype=torch.bfloat16)
        y_bf16 = F.linear(tx, w_bf16)
        y_hw = sm121_mxfp8_linear(tx, wq_cpu, ws_cpu)
        mxfp8_hw_abi = {
            "fp8_mismatch_bytes": byte_errors(wq_cpu, wq_ck),
            "scale_mismatch_bytes": byte_errors(ws_cpu, ws_ck),
            "fp8_exact_match_vs_ck_pct": round(fp8_match, 4),
            "e8m0_swizzled_exact_match_vs_ck_pct": round(e8m0_match, 4),
            "gemm_vs_bf16": metrics_fp64(y_bf16, y_hw),
        }
        del w_bf16, wq_cpu, ws_cpu, wq_ck, ws_ck, tx, y_bf16, y_hw
        mismatches = {}
        for k in sf.keys():
            if not k.endswith(".mxfp8_weight"):
                continue
            base = k.removesuffix(".mxfp8_weight")
            q, s = ck.quantize_mxfp8(f.get_tensor(base).to(device), pad_32x=True)
            mismatches[base] = [
                byte_errors(q, sf.get_tensor(k).to(device)),
                byte_errors(s, sf.get_tensor(base + ".mxfp8_scales").to(device)),
            ]
            del q, s
        mxfp8_hw_abi["all_dense_weight_scale_mismatch_bytes"] = mismatches
        torch.cuda.empty_cache()

    # Check NVFP4 live hardware GEMM on real expert 0 (W_gate_up [4096, 512] and W_down [512, 2048]) across M=1, 7, 16, 64!
    nvfp4_hw_abi = {}
    with safe_open(str(layer_dir / "rank0_moe_nvfp4.safetensors"), framework="pt", device="cpu") as rf:
        for tag, k_in in (("W_gate_up", 512), ("W_down", 2048)):
            w0 = pread_bf16_slice(shard_path, PREFIX + f"mlp.moe_mlp.{tag}", 0, 1)[0].to(device)
            q0 = rf.get_tensor(PREFIX + f"mlp.moe_mlp.{tag}.nvfp4_weight")[0].to(device)
            s0 = rf.get_tensor(PREFIX + f"mlp.moe_mlp.{tag}.nvfp4_scales")[0].to(device)
            g0 = rf.get_tensor(PREFIX + f"mlp.moe_mlp.{tag}.nvfp4_global_scale")[0].to(device)
            w0_dq = dequant_nvfp4_one(q0, s0, g0)
            per_m = {}
            for m_test in (1, 7, 16, 64):
                torch.manual_seed(100 + m_test)
                tx = torch.randn(m_test, k_in, device=device, dtype=torch.bfloat16) * 1.2
                yr = F.linear(tx, w0)
                ydq = F.linear(tx, w0_dq)
                yhw = sm121_nvfp4_linear(tx, q0, s0, g0)
                per_m[f"M={m_test}"] = {
                    "w4a16_cos": metrics_fp64(yr, ydq)["cos"],
                    "w4a4_hw_cos": metrics_fp64(yr, yhw)["cos"],
                    "w4a4_hw_snr_db": metrics_fp64(yr, yhw)["snr_db"],
                }
                if swap is not None:
                    from magi2_gb10.runtime.flashinfer_magi import grouped

                    yf = grouped([tx], q0[None], s0[None], g0[None], swap)[0]
                    per_m[f"M={m_test}"]["flashinfer_vs_bf16"] = metrics_fp64(yr, yf)
            nvfp4_hw_abi[tag] = per_m
            del w0, q0, s0, g0, w0_dq
            torch.cuda.empty_cache()

    print("[STEP 1] MXFP8 & NVFP4 hardware ABI checks DONE!", flush=True)
    S, valid = 512, 500
    torch.manual_seed(2026)
    rope, perm, inv_perm, sizes = geometry(device, args.empty_audio)
    # Realistic heavy-tailed + channel-scaled hidden state [S, 4 * 6144]
    ch_scale = (0.5 + 1.5 * torch.rand(NUM_STREAMS * HIDDEN, device=device)).clamp_max(2.0)
    x_in = (torch.randn(S, NUM_STREAMS * HIDDEN, device=device, dtype=torch.float32) * ch_scale).to(
        torch.bfloat16
    )
    # Inject a few realistic 5x channel spikes (stress-testing activation quantization!)
    x_in[:, ::512] *= 4.0
    x_in = x_in[perm]
    mem_before = torch.cuda.mem_get_info(0)[0] / (1024**3)
    print(f"[STEP 2] Running BF16 reference (free={mem_before:.2f} GiB)...", flush=True)
    ref = run_bf16_reference(shard_path, x_in, rope, perm, inv_perm, sizes, valid, device)
    mem_after_bf16 = torch.cuda.mem_get_info(0)[0] / (1024**3)
    print(
        f"[STEP 2] BF16 DONE (rank0_moe={ref['bf16_rank0_moe_ms']}ms, free={mem_after_bf16:.2f} GiB). Running W4A16/W8A16...",
        flush=True,
    )
    q_w4a16 = run_quantized(
        layer_dir, "w4a16_dequant", x_in, rope, perm, inv_perm, sizes, valid, device, args.split_dtype
    )
    torch.cuda.synchronize()
    runtime_start = time.perf_counter()
    q_runtime = run_quantized(
        layer_dir, "runtime_w4a16", x_in, rope, perm, inv_perm, sizes, valid, device, args.split_dtype
    )
    torch.cuda.synchronize()
    runtime_ms = (time.perf_counter() - runtime_start) * 1000
    print("[STEP 3] W4A16/W8A16 DONE. Running live SM121 HW W4A4/W8A8...", flush=True)
    q_hw = run_quantized(
        layer_dir, "sm121_hw_w4a4_w8a8", x_in, rope, perm, inv_perm, sizes, valid, device, args.split_dtype
    )
    mem_after_hw = torch.cuda.mem_get_info(0)[0] / (1024**3)
    print(
        f"[STEP 4] SM121 HW DONE (rank0_moe={q_hw.get('hw_rank0_moe_ms')}ms, free={mem_after_hw:.2f} GiB). Benchmarking Tier-1 M=4096...",
        flush=True,
    )

    def compare_run(cand):
        comp = {}
        select = inv_perm[:valid].cpu()
        for k in (
            "attn_out",
            "split_out",
            "shared_out",
            "modality_out",
            "moe_heads_out",
            "routed_out",
            "mlp_total",
            "layer_out",
        ):
            comp[k] = metrics_fp64(ref[k][select], cand[k][select])
        # Router top-8 overlap rate (exact set intersection / 8)
        r_ids = ref["router_ids"][:, select]  # [16, S, 8]
        c_ids = cand["router_ids"][:, select]
        exact_top1 = float((r_ids[..., 0] == c_ids[..., 0]).float().mean().item() * 100.0)
        # Fast vectorized top-8 set overlap
        overlap = (r_ids.unsqueeze(-1) == c_ids.unsqueeze(-2)).any(dim=-1).float().mean().item() * 100.0
        same = (r_ids.sort(-1).values == c_ids.sort(-1).values).all(-1)
        comp["head_token_same_set_pct"] = 100 * same.float().mean().item()
        comp["token_all_heads_same_set_pct"] = 100 * same.all(0).float().mean().item()
        comp["router_top1_exact_pct"] = round(exact_top1, 2)
        comp["router_top8_overlap_pct"] = round(overlap, 2)
        return comp

    # 3. Also benchmark dense Tier-1 linear latency (BF16 vs live SM121 MXFP8) at realistic per-rank seq len M=4096!
    dense_bench = {}
    with (
        safe_open(str(shard_path), framework="pt", device="cpu") as f,
        safe_open(str(layer_dir / "shared_dense_mxfp8.safetensors"), framework="pt", device="cpu") as sf,
    ):
        for name in (
            "attention.linear_qkv.weight",
            "attention.linear_proj.weight",
            "mlp.split_linear.weight",
            "mlp.merge_linear.weight",
        ):
            w = f.get_tensor(PREFIX + name).to(device)
            wq = sf.get_tensor(PREFIX + name + ".mxfp8_weight").to(device)
            ws = sf.get_tensor(PREFIX + name + ".mxfp8_scales").to(device)
            M_b = 4096
            xb = torch.randn(M_b, w.shape[1], device=device, dtype=torch.bfloat16)
            for _ in range(3):
                F.linear(xb, w)
                sm121_mxfp8_linear(xb, wq, ws)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(8):
                F.linear(xb, w)
            torch.cuda.synchronize()
            t_bf16 = (time.perf_counter() - t0) * 1000.0 / 8.0
            t0 = time.perf_counter()
            for _ in range(8):
                sm121_mxfp8_linear(xb, wq, ws)
            torch.cuda.synchronize()
            t_mx = (time.perf_counter() - t0) * 1000.0 / 8.0
            dense_bench[name] = {
                "shape": list(w.shape),
                "M": M_b,
                "bf16_ms": round(t_bf16, 3),
                "mxfp8_ms": round(t_mx, 3),
                "speedup": round(t_bf16 / t_mx, 2),
            }
            del w, wq, ws, xb
            torch.cuda.empty_cache()

    report = {
        "split_dtype": args.split_dtype,
        "flashinfer_swap": swap,
        "empty_audio": args.empty_audio,
        "gpu": torch.cuda.get_device_name(0),
        "layer": LAYER_IDX,
        "seq_len": S,
        "valid_tokens": valid,
        "free_uma_gib_before_after": [round(mem_before, 2), round(mem_after_bf16, 2), round(mem_after_hw, 2)],
        "mxfp8_hw_abi_check": mxfp8_hw_abi,
        "nvfp4_hw_abi_check": nvfp4_hw_abi,
        "e2e_w4a16_w8a16_vs_bf16": compare_run(q_w4a16),
        "e2e_w4a16_w8a8_vs_bf16": compare_run(q_runtime),
        "e2e_sm121_hw_w4a4_w8a8_vs_bf16": compare_run(q_hw),
        "flash": {k: q_runtime[k] for k in ("flash_ms", "flash_parity", "lse_max_error")},
        "timing": {
            "runtime_S512_with_io_four_serial_ranks_and_checks_ms": runtime_ms,
            "bf16_rank0_moe_eager_loop_ms_S512": ref["bf16_rank0_moe_ms"],
            "hw_nvfp4_rank0_moe_eager_loop_ms_S512": q_hw.get("hw_rank0_moe_ms"),
            "dense_tier1_M4096": dense_bench,
        },
    }
    out_json = pathlib.Path(f"layer02_v2_{args.split_dtype}_{args.empty_audio}.json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if len(mismatches) != 8 or any(any(pair) for pair in mismatches.values()):
        raise RuntimeError("MXFP8 ABI mismatch. See the layer-02 report.")


if __name__ == "__main__":
    main()
