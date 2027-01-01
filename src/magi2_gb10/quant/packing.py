#!/usr/bin/env python3
"""MAGI-2 CPU checkpoint packer (SM121 4/6 NVFP4 + MXFP8, Pure CPU 0-GPU).

Blackwell SM121 storage tiers:
- Tier 0 (FP32/BF16 untouched): router, attention.linear_g, sinks, mhc_attn/mlp, RMSNorms, adapters.
- Tier 1 (MXFP8 E4M3 + E8M0 cuBLAS 128x4 swizzled scales): attn qkv/proj, split/merge, shared & modality experts.
- Tier 2 (SM121 Four-Over-Six 4/6 NVFP4 E2M1 + swizzled FP8 E4M3 block-16 scales + per-expert FP32 global scale,
          EP-4 sharded into rank0..rank3 [4 heads x 256 experts = 1024 experts per rank]): W_gate_up, W_down.

No CUDA operations are needed.
Safety: Read-only on raw BF16 shards (NEVER deletes raw shards); binds official per-shard sizes
(26,514,411,376 B for 00004..00011 and 26,514,411,392 B for 00012..00039) + manifest SHA-256 verification.
"""

import hashlib
import json
import math
import os
import pathlib
import re
import struct
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
FP8_MAX = 448.0
SHARD_RE = re.compile(r"^model-(\d{5})-of-00041\.safetensors$")
TIER1_SUFFIXES = (
    ".attention.linear_qkv.weight",
    ".attention.linear_proj.weight",
    ".mlp.split_linear.weight",
    ".mlp.merge_linear.weight",
    ".mlp.shared_gate_up_proj.weight",
    ".mlp.shared_down_proj.weight",
    ".mlp.modality_gate_up_proj.weight",
    ".mlp.modality_down_proj.weight",
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fadvise_dontneed(path: pathlib.Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except Exception:
        pass


def pread_bf16_slice(path: pathlib.Path, hdr_info: dict, data_off: int, e_lo: int, e_hi: int) -> torch.Tensor:
    """Direct pread of [e_lo:e_hi, ...] from safetensors BF16 tensor (EOF-safe, dtype/shape-checked)."""
    if hdr_info.get("dtype") != "BF16":
        raise ValueError(f"expected BF16 tensor, got {hdr_info.get('dtype')}")
    shape = hdr_info["shape"]
    lo, hi = hdr_info["data_offsets"]
    if not (0 <= e_lo < e_hi <= shape[0]):
        raise ValueError(f"invalid slice [{e_lo}:{e_hi}] for shape {shape}")
    expected_total = 2
    for d in shape:
        expected_total *= d
    if (hi - lo) != expected_total:
        raise ValueError(f"byte span {hi - lo} != expected {expected_total} for BF16 shape {shape}")
    row_bytes = (hi - lo) // shape[0]
    total_bytes = (e_hi - e_lo) * row_bytes
    buf = bytearray(total_bytes)
    mv = memoryview(buf)
    base_off = data_off + lo + e_lo * row_bytes
    fd = os.open(str(path), os.O_RDONLY)
    try:
        pos = 0
        chunk = 64 * 1024 * 1024
        while pos < total_bytes:
            n = min(chunk, total_bytes - pos)
            b = os.pread(fd, n, base_off + pos)
            if not b:
                raise EOFError(f"unexpected EOF reading {path.name} at offset {base_off + pos}")
            mv[pos : pos + len(b)] = b
            pos += len(b)
        try:
            os.posix_fadvise(fd, base_off, total_bytes, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass
    finally:
        os.close(fd)
    return torch.frombuffer(buf, dtype=torch.bfloat16).view(e_hi - e_lo, *shape[1:])


def swizzle_128x4(unswizzled: torch.Tensor) -> torch.Tensor:
    """Swizzle [M, K_grp] (M % 128 == 0, K_grp % 4 == 0) into cuBLAS/Blackwell 128x4 tile order."""
    m, g = unswizzled.shape
    if m % 128 != 0 or g % 4 != 0:
        raise ValueError(f"swizzle_128x4 requires (M%128==0, G%4==0), got {(m, g)}")
    return unswizzled.reshape(m // 128, 4, 32, g // 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(m, g)


def unswizzle_128x4(swizzled: torch.Tensor) -> torch.Tensor:
    m, g = swizzled.shape
    return swizzled.reshape(m // 128, g // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(m, g)


def quantize_mxfp8_cpu(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-32 exponential scales followed by the 128x4 swizzle."""
    m, k = w.shape
    if m % 128 != 0 or k % 128 != 0:
        raise ValueError(f"MXFP8 requires multiples of 128, got {(m, k)}")
    xf = w.float().reshape(m, k // 32, 32)
    amax = xf.abs().amax(dim=-1)
    ratio = (amax * (1.0 / FP8_MAX)).clamp_min(1.17549435e-38)
    bits = ratio.view(torch.int32)
    exp_i = ((bits + 0x007FFFFF) >> 23).clamp(0, 254)
    exp_i = torch.where(amax <= 0.0, torch.zeros_like(exp_i), exp_i)
    scale_f32 = (exp_i << 23).view(torch.float32)
    inv_s = torch.where(amax <= 0.0, torch.zeros_like(scale_f32), 1.0 / scale_f32)
    q = (xf * inv_s.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).reshape(m, k).contiguous()
    s_swiz = swizzle_128x4(exp_i.to(torch.uint8).contiguous())
    return q, s_swiz


def dequantize_mxfp8_cpu(q: torch.Tensor, s_swiz: torch.Tensor) -> torch.Tensor:
    m, k = q.shape
    exp_u8 = unswizzle_128x4(s_swiz).to(torch.int32)
    scale_f32 = (exp_u8 << 23).view(torch.float32)
    scale_f32 = torch.where(exp_u8 == 0, torch.zeros_like(scale_f32), scale_f32)
    return (q.float().reshape(m, k // 32, 32) * scale_f32.unsqueeze(-1)).reshape(m, k)


def _cand_46(z_abs: torch.Tensor, a: torch.Tensor, g: torch.Tensor, d: float):
    # Four Over Six block scale candidate (arXiv 2512.02010)
    s = (a / (g * d)).clamp(max=FP8_MAX).to(torch.float8_e4m3fn).float()
    b = (s * g).unsqueeze(-1).clamp_min(1e-30)
    r = z_abs / b
    k = (
        (r > 0.25).to(torch.int32)
        + (r >= 0.75).to(torch.int32)
        + (r > 1.25).to(torch.int32)
        + (r >= 1.75).to(torch.int32)
        + (r > 2.5).to(torch.int32)
        + (r >= 3.5).to(torch.int32)
        + (r > 5.0).to(torch.int32)
    )
    val = E2M1_LUT[k]
    diff = z_abs - b * val
    err = (diff * diff).sum(dim=-1)
    return k, s, err


def quantize_nvfp4_46_batch(w_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [B, N, K] BF16 expert matrices into SM121 4/6 NVFP4 (per-expert global scale).

    Returns:
      q: [B, N, K//2] uint8 (CK nibble order: even=high nibble, odd=low nibble)
      s: [B, N, K//16] float8_e4m3fn (Blackwell 128x4 swizzled per expert)
      g: [B] float32 per-expert global scale = amax / 2688.0
    """
    B, N, K = w_batch.shape
    if N % 128 != 0 or K % 64 != 0:
        raise ValueError(f"NVFP4 4/6 requires (N%128==0, K%64==0), got {(B, N, K)}")
    zf = w_batch.float()
    g = (zf.abs().amax(dim=(1, 2)) / 2688.0).clamp_min(1e-12)  # [B]
    z_blk = zf.reshape(B, N, K // 16, 16)
    z_abs = z_blk.abs()
    a = z_abs.amax(dim=-1)  # [B, N, K//16]
    g_b = g[:, None, None]

    k6, s6, e6 = _cand_46(z_abs, a, g_b, 6.0)
    k4, s4, e4 = _cand_46(z_abs, a, g_b, 4.0)
    use4 = e4 < e6  # ties keep /6
    k = torch.where(use4.unsqueeze(-1), k4, k6).to(torch.uint8)
    s = torch.where(use4, s4, s6).to(torch.float8_e4m3fn)

    sign = ((z_blk.view(torch.int32) >> 28) & 8).to(torch.uint8)
    code = (k | sign).reshape(B, N, K // 2, 2)
    q = ((code[..., 0] << 4) | code[..., 1]).contiguous()  # [B, N, K//2] uint8

    # Swizzle each expert's [N, K//16] scales into Blackwell 128x4 tile order
    s_swiz = (
        s.reshape(B, N // 128, 4, 32, K // 64, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(B, N, K // 16)
    )
    return q, s_swiz, g.contiguous()


def dequantize_nvfp4_46_one(q: torch.Tensor, s_swiz: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    N, K2 = q.shape
    K = K2 * 2
    high = (q >> 4) & 0xF
    low = q & 0xF
    code = torch.stack((high, low), dim=-1).reshape(N, K // 16, 16)
    mag = E2M1_LUT[(code & 7).to(torch.int64)]
    sgn = torch.where((code & 8) != 0, -1.0, 1.0)
    s_un = unswizzle_128x4(s_swiz).float()
    return (sgn * mag * (s_un * g.float()).unsqueeze(-1)).reshape(N, K)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Chunked float64 cosine similarity (immune to float32 torch.dot ULP saturation on >10M-element tensors)."""
    af = a.reshape(-1)
    bf = b.reshape(-1)
    n = af.numel()
    dot = 0.0
    na = 0.0
    nb = 0.0
    blk = 4_194_304  # 4M elems -> <=32 MB working buffer in FP64
    for i in range(0, n, blk):
        xa = af[i : i + blk].to(torch.float64)
        xb = bf[i : i + blk].to(torch.float64)
        dot += float(torch.dot(xa, xb))
        na += float(torch.dot(xa, xa))
        nb += float(torch.dot(xb, xb))
    denom = max((na * nb) ** 0.5, 1e-12)
    return float(dot / denom)


def expert_cosines(w, codes, scales, global_scale):
    """Accumulate one FP64 cosine per expert, decoding bounded row slabs in parallel."""
    batch, rows, width = w.shape
    groups = width // 16
    if (batch < 1 or width % 64 or rows % 128 or codes.shape != (batch, rows, width // 2)
            or scales.shape != (batch, rows, groups) or global_scale.shape != (batch,)):
        raise ValueError("Incompatible expert audit tensors")
    table = torch.cat((E2M1_LUT, -E2M1_LUT))
    dot, norm_x, norm_y = torch.zeros((3, batch), dtype=torch.float64).unbind()
    block = max(128, (4_194_304 // (batch * width) // 128) * 128)
    for start in range(0, rows, block):
        sl = slice(start, start + block)
        q = codes[:, sl]
        values = torch.stack((q >> 4, q & 15), dim=-1).reshape(batch, -1, groups, 16)
        # Each group of 128 rows is independently swizzled.
        s = unswizzle_128x4(scales[:, sl].reshape(-1, groups)).reshape(batch, -1, groups)
        factor = s.float() * global_scale[:, None, None].float()
        y = (table[values.long()] * factor[..., None]).reshape(batch, -1).double()
        x = w[:, sl].reshape(batch, -1).double()
        dot += (x * y).sum(1)
        norm_x += (x * x).sum(1)
        norm_y += (y * y).sum(1)
    return dot / (norm_x * norm_y).sqrt().clamp_min(1e-12)


def expert_floor(cosines):
    if (cosines.ndim != 1 or not cosines.numel() or not torch.isfinite(cosines).all()
            or (cosines < .985).any() or (cosines > 1.000001).any()):
        raise ValueError("NVFP4 all-expert lower bound failed")
    return float(cosines.min())


def _publish(path, writer):
    from tempfile import NamedTemporaryFile
    from magi2_gb10.quant.stage import durable_move

    if path.is_symlink():
        raise ValueError("Unsafe quantization destination")
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = pathlib.Path(file.name)
    try:
        writer(tmp)
        if path.exists():
            if sha256_file(path) != sha256_file(tmp):
                raise FileExistsError(f"Conflicting part from a previous run: {path}")
        else:
            durable_move(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def quantize_moe_shard(shard_path: pathlib.Path, out_root: pathlib.Path, world_size: int = 4) -> dict:
    m = SHARD_RE.match(shard_path.name)
    if not m:
        raise ValueError(f"Not a MAGI-2 shard: {shard_path.name}")
    shard_idx = int(m.group(1))
    if not (4 <= shard_idx <= 39):
        raise ValueError(f"Shard {shard_idx} is not a MoE layer shard (4..39)")
    layer_idx = shard_idx - 2  # model-00004 == block.layers.2
    layer_dir = out_root / f"layer_{layer_idx:02d}"
    layer_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = layer_dir / "manifest.json"
    if layer_dir.is_symlink() or manifest_path.is_symlink() or world_size != 4:
        raise ValueError("Expected a private EP4 layer directory")
    if manifest_path.exists():
        from magi2_gb10.quant.stage import seal

        return seal(layer_idx, deep=True, source=shard_path, packed=layer_dir)

    t0 = time.time()
    prefix = f"block.layers.{layer_idx}."
    shared_tensors: dict[str, torch.Tensor] = {}
    audit_mxfp8: dict[str, float] = {}
    audit_nvfp4: dict[str, float] = {}

    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        # 1. Tier 0 (untouched FP32/BF16) and Tier 1 (MXFP8)
        for k in keys:
            if k.endswith(".moe_mlp.W_gate_up") or k.endswith(".moe_mlp.W_down"):
                continue
            t = f.get_tensor(k)
            if k.endswith(TIER1_SUFFIXES):
                q, s = quantize_mxfp8_cpu(t)
                shared_tensors[k + ".mxfp8_weight"] = q
                shared_tensors[k + ".mxfp8_scales"] = s
                cos = cosine_sim(t, dequantize_mxfp8_cpu(q, s))
                audit_mxfp8[k] = round(cos, 6)
                if not torch.isfinite(q.float()).all() or not math.isfinite(cos) or cos < 0.998:
                    raise RuntimeError(f"MXFP8 gate failed on {k}: cos={cos}")
            else:
                shared_tensors[k] = t.contiguous()

        shared_path = layer_dir / "shared_dense_mxfp8.safetensors"
        _publish(shared_path, lambda p: save_file(shared_tensors, str(p)))
        del shared_tensors

        # 2. Tier 2 (EP-4 sharded SM121 4/6 NVFP4, streaming 1 rank = 4 heads = 1024 experts at a time via pread!)
        gu_key = prefix + "mlp.moe_mlp.W_gate_up"
        dn_key = prefix + "mlp.moe_mlp.W_down"
        fd_hdr = os.open(str(shard_path), os.O_RDONLY)
        try:
            hdr_len = struct.unpack("<Q", os.pread(fd_hdr, 8, 0))[0]
            st_hdr = json.loads(os.pread(fd_hdr, hdr_len, 8))
            data_off = 8 + hdr_len
        finally:
            os.close(fd_hdr)
        gu_info = st_hdr[gu_key]
        dn_info = st_hdr[dn_key]
        if gu_info.get("shape") != [4096, 4096, 512] or dn_info.get("shape") != [4096, 512, 2048]:
            raise ValueError(f"unexpected MoE shapes: gu={gu_info.get('shape')} dn={dn_info.get('shape')}")
        total_e = gu_info["shape"][0]  # 16 * 256 = 4096
        if world_size != 4 or total_e % world_size != 0:
            raise ValueError(f"EP-4 required and total_experts {total_e} must divide {world_size}")
        per_rank = total_e // world_size  # 1024

        rank_files = {}
        for r in range(world_size):
            r_lo = r * per_rank
            rank_out: dict[str, torch.Tensor] = {}
            for tag, info, full_key in (("W_gate_up", gu_info, gu_key), ("W_down", dn_info, dn_key)):
                shape = info["shape"]
                N, K = shape[1], shape[2]
                q_all = torch.empty((per_rank, N, K // 2), dtype=torch.uint8)
                s_all = torch.empty((per_rank, N, K // 16), dtype=torch.float8_e4m3fn)
                g_all = torch.empty((per_rank,), dtype=torch.float32)
                step = 64  # ~256 MiB input slice per step (peak working RAM ~2-3 GiB)
                cos_samples = []
                for off in range(0, per_rank, step):
                    end = min(off + step, per_rank)
                    wb = pread_bf16_slice(shard_path, info, data_off, r_lo + off, r_lo + end)
                    qb, sb, gb = quantize_nvfp4_46_batch(wb)
                    q_all[off:end] = qb
                    s_all[off:end] = sb
                    g_all[off:end] = gb
                    cos_samples.append(expert_cosines(wb, qb, sb, gb))
                cosines = torch.cat(cos_samples)
                if cosines.numel() != per_rank:
                    raise ValueError("Incomplete expert audit")
                min_cos = expert_floor(cosines)
                audit_nvfp4[f"rank{r}.{tag}"] = round(min_cos, 6)
                if not math.isfinite(min_cos) or min_cos < 0.985:
                    raise RuntimeError(
                        f"NVFP4 gate failed on layer {layer_idx} rank {r} {tag}: min_cos={min_cos}"
                    )
                rank_out[full_key + ".nvfp4_weight"] = q_all
                rank_out[full_key + ".nvfp4_scales"] = s_all
                rank_out[full_key + ".nvfp4_global_scale"] = g_all

            rp = layer_dir / f"rank{r}_moe_nvfp4.safetensors"
            _publish(rp, lambda p: save_file(rank_out, str(p)))
            rank_files[rp.name] = {"size": rp.stat().st_size, "sha256": sha256_file(rp)}
            fadvise_dontneed(rp)
            del rank_out

    fadvise_dontneed(shard_path)
    out_files = {
        "shared_dense_mxfp8.safetensors": {
            "size": shared_path.stat().st_size,
            "sha256": sha256_file(shared_path),
        },
        **rank_files,
    }
    total_out_gb = sum(v["size"] for v in out_files.values()) / 1e9
    elapsed_s = round(time.time() - t0, 2)
    manifest = {
        "format": "magi2_sm121_46_nvfp4_mxfp8_v1",
        "layer": layer_idx,
        "source_shard": shard_path.name,
        "source_size": shard_path.stat().st_size,
        "world_size": world_size,
        "experts_checked_per_projection": per_rank,
        "elapsed_s": elapsed_s,
        "output_total_gb": round(total_out_gb, 3),
        "compression_ratio": round(shard_path.stat().st_size / sum(v["size"] for v in out_files.values()), 3),
        "min_mxfp8_cos": min(audit_mxfp8.values()) if audit_mxfp8 else 1.0,
        "min_nvfp4_cos": min(audit_nvfp4.values()) if audit_nvfp4 else 1.0,
        "audit_mxfp8": audit_mxfp8,
        "audit_nvfp4": audit_nvfp4,
        "files": out_files,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _publish(manifest_path, lambda p: p.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))
    return manifest


def self_test():
    torch.manual_seed(0)
    # 1. Verify swizzle_128x4 matches exact SM121 address formula!
    N, K = 512, 2048
    G = K // 16
    s_test = torch.arange(N * G, dtype=torch.int32).reshape(N, G)
    sw = swizzle_128x4(s_test).reshape(-1)
    row = torch.arange(N)[:, None]
    col = torch.arange(G)[None, :]
    addr = ((row // 128 * (K // 64) + col // 4) * 32 + row % 32) * 16 + (row // 32 % 4) * 4 + col % 4
    ref = torch.empty(N * G, dtype=torch.int32)
    ref[addr.reshape(-1)] = s_test.reshape(-1)
    if not (torch.equal(sw, ref)):
        raise ValueError("swizzle_128x4 mismatch vs SM121!")
    if not (torch.equal(unswizzle_128x4(sw.reshape(N, G)), s_test)):
        raise ValueError("unswizzle failed!")

    # 2. Verify NVFP4 4/6 round-trip on [2, 512, 2048] and [2, 4096, 512]
    for shape in ((2, 512, 2048), (2, 4096, 512)):
        w = torch.randn(shape, dtype=torch.bfloat16) * 0.02
        q, s, g = quantize_nvfp4_46_batch(w)
        dq = dequantize_nvfp4_46_one(q[0], s[0], g[0])
        cos = cosine_sim(w[0], dq)
        if not (cos > 0.992):
            raise ValueError(f"NVFP4 cos too low: {cos}")
        print(f"SELF_TEST NVFP4 {shape}: cos={cos:.6f} q={tuple(q.shape)} s={tuple(s.shape)}")

    # 3. Verify MXFP8 round-trip on [1024, 1024] + large-tensor FP64 cosine stability (75M elems)
    wm = torch.randn((1024, 1024), dtype=torch.bfloat16) * 0.02
    qm, sm = quantize_mxfp8_cpu(wm)
    cos_m = cosine_sim(wm, dequantize_mxfp8_cpu(qm, sm))
    if not (cos_m > 0.999):
        raise ValueError(f"MXFP8 cos too low: {cos_m}")
    big = torch.full((12288, 6144), 0.018, dtype=torch.bfloat16)
    cos_big = cosine_sim(big, big)
    if not (cos_big > 0.999999):
        raise ValueError(f"FP64 cosine regression on 75M tensor: {cos_big}")
    print(f"SELF_TEST MXFP8 (1024,1024): cos={cos_m:.6f} | 75M self_cos={cos_big:.8f}")
