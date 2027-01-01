# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Modifications Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# Spatial halo partitioning adaptation Copyright 2026 MAGI-2 GB10 Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapts the Apache-2.0 Wan2.2 Decoder3d forward caching loop
# (https://github.com/Wan-Video/Wan2.2, wan/modules/vae2_2.py) and its published
# 48-channel latent statistics for 4-node spatial halo strip decoding on GB10.
"""Spatially partitioned 4-node SP-4 Wan2.2_VAE decoder with 4-frame uint8 streaming.

Supports exact FP32 decoding (`mixed=False`) and mixed BF16-convolution / FP32-norm decoding
(`mixed=True`, leaving residual paths, temporal `feat_cache`, global attention, RMSNorm, and
SP-4 strip assembly in FP32).

Partitioning assumptions for this exact Wan architecture:
- Replicates `conv1 -> middle (global AttentionBlock) -> upsamples[0]` identically on all 4 ranks
  at coarse spatial grid (H1, W1) = (2*H_lat, 2*W_lat).
- Splits the longer spatial axis (H1 for portrait 9:16, W1 for landscape 16:9) into 4 load-balanced
  core strips with an exact receptive-field halo of `HALO = 12` rows/cols at (H1, W1):
    * head CausalConv3d(3x3) at 4x: radius 1
    * upsamples[3] (3 ResBlocks x 2 conv3x3) at 4x: radius 6  -> total 7 at 4x
    * upsamples[2] Resample(2x + conv3x3): (7+1)/2 = 4 at 2x + 6 (3 ResBlocks) = 10 at 2x
    * upsamples[1] Resample(2x + conv3x3): ceil((10+1)/2) = 6 at 1x + 6 (3 ResBlocks) = 12 at 1x
- Therefore ZERO inner-layer communication is required, temporal `feat_cache` is local at every
  frame. FP32 tiling can round differently. Validate pixel deltas along every seam.
- Decodes 1 latent frame (= 4 RGB frames; frame 0 = 1 RGB frame) at a time, converts each strip
  immediately to uint8, and gathers tiny uint8 strips to Rank 0 — eliminating the multi-GiB FP32
  full-video `torch.cat` spike during long-clip FP32 decoding.
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
from inference.model.vae2_2 import (
    CACHE_T,
    ResidualBlock,
    WanVAE_,
    count_conv3d,
    unpatchify,
)
from torch import nn

HALO_H1 = 12  # Exact receptive-field radius at output of upsamples[0]
UP_FACTOR_AFTER_U0 = 8  # upsamples[1] (2x) * upsamples[2] (2x) * unpatchify (2x)

WAN22_MEAN = [
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.1570,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.1230,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.0520,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
]
WAN22_STD = [
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.4990,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.0600,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
]


def load_decoder_only_wan22(vae_path: Path, device: torch.device) -> tuple[WanVAE_, list[torch.Tensor]]:
    """Load ONLY conv2 + decoder (~2.22 GiB FP32) of Wan2.2_VAE onto device."""
    sd_full = torch.load(str(vae_path), map_location="cpu", weights_only=True)
    dec_sd = {k: v for k, v in sd_full.items() if k.startswith(("decoder.", "conv2."))}
    del sd_full
    with torch.device("meta"):
        model = WanVAE_(
            dim=160,
            dec_dim=256,
            z_dim=48,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            attn_scales=[],
            temporal_downsample=[False, True, True],
            dropout=0.0,
        )
    missing, extra = model.load_state_dict(dec_sd, strict=False, assign=True)
    if extra or any(k.startswith(("decoder.", "conv2.")) for k in missing):
        raise ValueError("Incomplete Wan decoder state")
    del dec_sd
    model.decoder.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    model.conv2.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    model.encoder = nn.Identity()
    model.conv1 = nn.Identity()
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        with open(vae_path, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    mean = torch.tensor(WAN22_MEAN, dtype=torch.float32, device=device)
    std = torch.tensor(WAN22_STD, dtype=torch.float32, device=device)
    return model, [mean, 1.0 / std]


def compute_balanced_strips(
    total_len: int, world_size: int = 4, halo: int = HALO_H1
) -> list[tuple[int, int, int, int]]:
    """Compute load-balanced (core_lo, core_hi, halo_lo, halo_hi) per rank so edge ranks
    (which only pay 1 halo) own slightly wider cores than interior ranks (which pay 2 halos)."""
    if world_size != 4 or total_len < 4 or halo < 0:
        raise ValueError("Invalid SP-4 strip geometry")
    # Equalize the cost of core plus halo. On tiny axes every halo may clip.
    c_mid = max(1, (total_len - 2 * halo) // 4)
    left, right = divmod(total_len - 2 * c_mid, 2)
    sizes = [left + right, c_mid, c_mid, left]
    if total_len < 2 * halo + 4:
        n, r = divmod(total_len, 4)
        sizes = [n + int(i < r) for i in range(4)]
    strips = []
    cur = 0
    for sz in sizes:
        lo, hi = cur, cur + sz
        hlo = max(0, lo - halo)
        hhi = min(total_len, hi + halo)
        strips.append((lo, hi, hlo, hhi))
        cur = hi
    return strips


@torch.no_grad()
def _decoder_step_sp4(
    dec: nn.Module,
    x_chunk: torch.Tensor,
    feat_cache: list,
    first_chunk: bool,
    split_dim: int,
    halo_lo: int,
    halo_hi: int,
) -> torch.Tensor:
    """Execute one temporal chunk of Decoder3d:
    - Replicated conv1 -> middle -> upsamples[0] on full coarse spatial grid
    - Spatial slice [halo_lo:halo_hi] along `split_dim` (3=H, 4=W)
    - Rank-local upsamples[1..3] -> head -> unpatchify(2)
    """
    feat_idx = [0]

    # 1. conv1 (replicated)
    idx = feat_idx[0]
    cache_x = x_chunk[:, :, -CACHE_T:, :, :].clone()
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        cache_x = torch.cat([feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
    x = dec.conv1(x_chunk, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1

    # 2. middle (replicated — preserves exact global AttentionBlock!)
    for layer in dec.middle:
        if isinstance(layer, ResidualBlock):
            x = layer(x, feat_cache, feat_idx)
        else:
            x = layer(x)

    # 3. upsamples[0] (replicated -> reaches 2x coarse spatial grid H1 x W1)
    x = dec.upsamples[0](x, feat_cache, feat_idx, first_chunk)

    # 4. Spatial slice to this rank's strip + exact +-12 halo!
    if split_dim == 3:
        x = x[:, :, :, halo_lo:halo_hi, :].contiguous()
    else:
        x = x[:, :, :, :, halo_lo:halo_hi].contiguous()

    # 5. upsamples[1], upsamples[2], upsamples[3] (rank-local strip only!)
    for u_idx in range(1, len(dec.upsamples)):
        x = dec.upsamples[u_idx](x, feat_cache, feat_idx, first_chunk)

    # 6. head (rank-local strip only!)
    for layer in dec.head:
        if isinstance(layer, nn.Conv3d):
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x],
                    dim=2,
                )
            x = layer(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = layer(x)

    return unpatchify(x, patch_size=2)


@torch.no_grad()
def decode_video_sp4(
    video_latent_cpu: Optional[torch.Tensor],
    rank: int,
    device: torch.device,
    vae_path: Path,
    tail_dup: int = 0,
    mixed: bool = False,
) -> tuple[Optional[np.ndarray], dict]:
    """Decode video latent [C=48, T, H_lat, W_lat] across 4 ranks using SP-4 Wan2.2_VAE.

    When `mixed=True`, Conv2d/Conv3d layers run in BF16 while residual paths, temporal cache,
    attention, RMSNorm, and SP-4 strip assembly remain in FP32. Streams 1 latent frame
    (= 1 or 4 RGB frames) at a time directly to uint8 on CPU.
    Returns (frames [T_rgb + tail_dup, H_rgb, W_rgb, 3] uint8 on rank 0 else None, stats).
    """
    if not (dist.is_initialized() and dist.get_world_size() == 4):
        raise ValueError('stage_c_sp4_decode: dist.is_initialized() and dist.get_world_size() == 4')
    t0 = time.perf_counter()

    # Broadcast latent shape from rank 0 and transfer [1, 48, T, H, W] to all 4 ranks (~16 MB)
    shape = list(video_latent_cpu.shape) if rank == 0 and video_latent_cpu is not None else []
    meta = [shape]
    dist.broadcast_object_list(meta, src=0)
    shape = meta[0]
    if len(shape) != 4 or shape[0] != 48 or min(shape[1:]) <= 0 or tail_dup not in (0, 1):
        raise ValueError("Bad decoder input")
    if rank != dist.get_rank():
        raise RuntimeError("Invalid decoder rank")
    from magi2_gb10.runtime.unified_resident import checked_local
    with checked_local(torch, dist, device, "Stage C latent preparation failed"):
        if rank == 0:
            z = video_latent_cpu[None].to(device=device, dtype=torch.float32).contiguous()
        else:
            z = torch.empty((1, *shape), device=device, dtype=torch.float32)
    dist.broadcast(z, src=0)
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite input latents")

    # Load decoder-only Wan2.2_VAE (~2.22 GiB FP32; optionally cast Conv2d/Conv3d to BF16)
    vae_model, scale = load_decoder_only_wan22(vae_path, device)
    audit = {"conv_layers": 0, "norm_layers": 0, "conv_calls": 0, "norm_calls": 0}
    if mixed:
        # Residual path, temporal cache, attention, RMSNorm, and SP-4 assembly remain FP32.
        def bf_inputs(_module, inputs):
            return tuple(x.bfloat16() if isinstance(x, torch.Tensor) else x for x in inputs)

        def cast_output(_module, _inputs, out):
            if out.dtype != torch.bfloat16:
                raise RuntimeError("Convolution did not produce bfloat16")
            audit["conv_calls"] += 1
            return out.float()

        def fp_inputs(module, inputs):
            if inputs[0].dtype != torch.float32 or module.gamma.dtype != torch.float32:
                raise RuntimeError("RMS normalization is not float32")
            audit["norm_calls"] += 1

        for sub in (vae_model.conv2, vae_model.decoder):
            for layer in sub.modules():
                if isinstance(layer, (nn.Conv2d, nn.Conv3d)):
                    layer.to(dtype=torch.bfloat16)
                    layer.register_forward_pre_hook(bf_inputs)
                    layer.register_forward_hook(cast_output)
                    audit["conv_layers"] += 1
                elif type(layer).__name__ == "RMSNorm":
                    layer.register_forward_pre_hook(fp_inputs)
                    audit["norm_layers"] += 1
    torch.cuda.synchronize()
    t_loaded = time.perf_counter()

    # Unscale + conv2
    z = z / scale[1].view(1, vae_model.z_dim, 1, 1, 1) + scale[0].view(1, vae_model.z_dim, 1, 1, 1)
    x_all = vae_model.conv2(z)
    del z

    _, _, T_lat, H_lat, W_lat = x_all.shape
    H1, W1 = H_lat * 2, W_lat * 2
    split_dim = 3 if H1 >= W1 else 4
    axis_len = H1 if split_dim == 3 else W1
    strips = compute_balanced_strips(axis_len, world_size=4, halo=HALO_H1)
    core_lo, core_hi, halo_lo, halo_hi = strips[rank]

    # Pixel-space trim offsets after upsamples[1..3] + unpatchify (8x total after upsamples[0])
    trim_lo = (core_lo - halo_lo) * UP_FACTOR_AFTER_U0
    core_px = (core_hi - core_lo) * UP_FACTOR_AFTER_U0
    max_core_px = max((hi - lo) * UP_FACTOR_AFTER_U0 for lo, hi, _, _ in strips)

    # Initialize decoder temporal feature cache
    n_conv = count_conv3d(vae_model.decoder)
    feat_cache = [None] * n_conv

    native = 1 + 4 * (T_lat - 1)
    with checked_local(torch, dist, device, "Stage C frame allocation failed"):
        frames_out = np.empty((native + tail_dup, H_lat * 16, W_lat * 16, 3), np.uint8) if rank == 0 else None
    offset = 0
    flags = torch.empty(T_lat, device=device, dtype=torch.int32)
    for i in range(T_lat):
        x_chunk = x_all[:, :, i : i + 1, :, :]
        y_strip = _decoder_step_sp4(
            vae_model.decoder,
            x_chunk,
            feat_cache,
            first_chunk=(i == 0),
            split_dim=split_dim,
            halo_lo=halo_lo,
            halo_hi=halo_hi,
        )
        # Trim halo to exact core strip!
        if split_dim == 3:
            y_core = y_strip[0, :, :, trim_lo : trim_lo + core_px, :]
        else:
            y_core = y_strip[0, :, :, :, trim_lo : trim_lo + core_px]
        del y_strip

        flags[i] = (~torch.isfinite(y_core).all()).int()

        # Exact match to stage_c_decode.py uint8 conversion (clamped [-1, 1])
        u8_strip = (
            y_core.clamp_(-1.0, 1.0)
            .mul_(0.5)
            .add_(0.5)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .add_(0.5)
            .byte()
            .permute(1, 2, 3, 0)
            .contiguous()
        )  # [t_out, h_s, w_s, 3] uint8
        del y_core

        # Pad along split pixel axis to max_core_px for fast NCCL gather to rank 0
        t_out, hs, ws, _ = u8_strip.shape
        px_dim = 1 if split_dim == 3 else 2
        pad_len = max_core_px - u8_strip.shape[px_dim]
        if pad_len > 0:
            if px_dim == 1:
                send_buf = torch.zeros((t_out, max_core_px, ws, 3), dtype=torch.uint8, device=device)
                send_buf[:, :hs] = u8_strip
            else:
                send_buf = torch.zeros((t_out, hs, max_core_px, 3), dtype=torch.uint8, device=device)
                send_buf[:, :, :ws] = u8_strip
        else:
            send_buf = u8_strip
        del u8_strip

        # Use ring collective all_gather (switchless CX7 ring has no diagonal P2P between rank 0 and rank 2!)
        gather_list = [torch.empty_like(send_buf) for _ in range(4)]
        dist.all_gather(gather_list, send_buf)
        del send_buf

        with checked_local(torch, dist, device, "Stage C strip assembly failed"):
            if rank == 0:
                if not (t_out == (1 if i == 0 else 4)):
                    raise ValueError('stage_c_sp4_decode: t_out == (1 if i == 0 else 4)')
                chunk = frames_out[offset : offset + t_out]
                for r_i, (lo_i, hi_i, _, _) in enumerate(strips):
                    low, high = lo_i * UP_FACTOR_AFTER_U0, hi_i * UP_FACTOR_AFTER_U0
                    if px_dim == 1:
                        chunk[:, low:high] = gather_list[r_i][:, : high - low].cpu().numpy()
                    else:
                        chunk[:, :, low:high] = gather_list[r_i][:, :, : high - low].cpu().numpy()
                offset += t_out
        del gather_list, x_chunk

    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    if flags.amax().item():
        bad_idx = torch.nonzero(flags).flatten().tolist()
        raise ValueError(f"Nonfinite SP-4 VAE output at latent frames {bad_idx}")
    with checked_local(torch, dist, device, "Stage C precision audit failed"):
        if mixed and not (audit["conv_calls"] and audit["norm_calls"]):
            raise RuntimeError("Missing convolution or normalization checks")
    torch.cuda.synchronize()
    t_decoded = time.perf_counter()

    peak_alloc = torch.cuda.max_memory_allocated()
    peak_res = torch.cuda.max_memory_reserved()

    del x_all, feat_cache, vae_model, scale
    gc.collect()
    dist.barrier()

    with checked_local(torch, dist, device, "Stage C final assembly failed"):
        if rank == 0:
            if offset != native:
                raise ValueError("Wrong number of stitched frames")
            if tail_dup:
                frames_out[native:] = frames_out[native - 1]

        if rank == 0 and frames_out.shape != (
            1 + (T_lat - 1) * 4 + tail_dup,
            H_lat * 16,
            W_lat * 16,
            3,
        ):
            raise RuntimeError("Invalid assembled shape")
    stats = {
        "decoder": "wan_sp4",
        "dtype": "bf16_conv_fp32_norm" if mixed else "torch.float32",
        "dtype_audit": audit,
        "host_finite_syncs": 1,
        "checked_latents": int(T_lat),
        "split_dim": "H" if split_dim == 3 else "W",
        "strips": strips,
        "load_s": round(t_loaded - t0, 3),
        "decode_s": round(t_decoded - t_loaded, 3),
        "total_s": round(t_decoded - t0, 3),
        "native_frames": int(1 + 4 * (T_lat - 1)),
        "tail": tail_dup,
        "peak_allocated_gib": round(peak_alloc / (1024**3), 3),
        "peak_reserved_gib": round(peak_res / (1024**3), 3),
    }
    return frames_out, stats
