"""Same-process 2-layer double-buffered streaming BF16 Qwen3.5-27B TP-4 encoder.

Key properties:
- Runs INSIDE an existing 4-rank NCCL world (even while the 85.87 GiB DiT is resident!).
- Bounded host staging without mmap: uses os.pread into two reusable pinned buffers
  + immediate os.posix_fadvise(..., POSIX_FADV_DONTNEED).
- Peak weight VRAM:
    * Phase 1 (Embed + Vision): ~873 MiB/rank (freed immediately after _embed).
    * Phase 2 (Language Layers 0..61): <= 2 layers (~385 MiB/rank) + 2 pinned host slots (size derived from file layout).
    * Phase 3 (Rank 0 media encoding): encoder-only Wan2.2_VAE (~410 MiB FP32 weights).
- Bit-accurate parity with offline full-loaded Qwen3.5-27B TP-4 (`stage_a_encode_tp4.py`).
"""

from __future__ import annotations

import gc
import json
import math
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
from magi2_gb10.runtime.stage_a_encode_tp4 import ROOT, source_dtype
from magi2_gb10.runtime.stage_a_encode_tp4 import build as build_tp4_meta
from torch import nn
from transformers import AutoProcessor, Qwen3_5Config, __version__
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import create_recurrent_attention_mask

ST_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "U8": torch.uint8,
    "I64": torch.int64,
    "I32": torch.int32,
}
PAGE = os.sysconf("SC_PAGE_SIZE")
# Hidden state index 61 in MAGI-2 (output of decoder layer 61 -> hidden_states[-3] of 65).
# Verified against offline TP-4 Qwen3.5-27B hidden states; overrideable via argument.
TARGET_LAST_LAYER = 61


def _read_exact(fd: int, buf: memoryview, offset: int) -> None:
    while len(buf):
        n = os.preadv(fd, [buf], offset)
        if not n:
            raise EOFError(f"Short read at offset {offset}")
        buf = buf[n:]
        offset += n


class _SafetensorsPreadReader:
    """Zero-mmap safetensors pread reader with immediate page-cache eviction."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fd = os.open(str(path), os.O_RDONLY)
        try:
            head = bytearray(8)
            _read_exact(self.fd, memoryview(head), 0)
            self.hdr_len = struct.unpack("<Q", head)[0]
            if not 2 <= self.hdr_len <= 100_000_000:
                raise ValueError("Invalid safetensors header")
            self.data_base = 8 + self.hdr_len
            raw_hdr = bytearray(self.hdr_len)
            _read_exact(self.fd, memoryview(raw_hdr), 8)
            meta = json.loads(raw_hdr)
            meta.pop("__metadata__", None)
            offset = 0
            for key, v in sorted(meta.items(), key=lambda e: e[1]["data_offsets"]):
                lo, hi = v["data_offsets"]
                dt = ST_DTYPES[v["dtype"]]
                shape = v["shape"]
                if (
                    lo != offset
                    or any(n < 0 for n in shape)
                    or hi - lo != math.prod(shape) * dt.itemsize
                ):
                    raise ValueError(f"Invalid tensor bounds for {key}")
                offset = hi
            if self.data_base + offset != os.fstat(self.fd).st_size:
                raise ValueError("Incorrect safetensors length")
            self.meta = meta
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.fd >= 0:
            try:
                os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            os.close(self.fd)
            self.fd = -1

    def group_bytes(self, keys: list[str]) -> int:
        return sum(
            self.meta[k]["data_offsets"][1] - self.meta[k]["data_offsets"][0]
            for k in keys
        )

    def read_group_into_pinned(
        self, keys: list[str], pinned_u8: torch.Tensor
    ) -> list[tuple[str, torch.Tensor, list[int], torch.dtype]]:
        """Read all `keys` sequentially into `pinned_u8`, returning CPU tensor views."""
        ordered = sorted(keys, key=lambda k: self.meta[k]["data_offsets"][0])
        mv = memoryview(pinned_u8.numpy())
        views: list[tuple[str, torch.Tensor, list[int], torch.dtype]] = []
        cursor = 0
        min_off = None
        max_end = 0
        for k in ordered:
            spec = self.meta[k]
            lo, hi = spec["data_offsets"]
            nbytes = hi - lo
            # Align to 16 bytes inside pinned buffer for clean dtype reinterpretation
            pad = (-cursor) & 15
            cursor += pad
            if cursor + nbytes > pinned_u8.numel():
                raise MemoryError(
                    f"Pinned buffer {pinned_u8.numel()} too small for {cursor + nbytes}"
                )
            file_off = self.data_base + lo
            _read_exact(self.fd, mv[cursor : cursor + nbytes], file_off)
            if min_off is None:
                min_off = file_off
            max_end = max(max_end, file_off + nbytes)
            dt = ST_DTYPES[spec["dtype"]]
            t_cpu = pinned_u8[cursor : cursor + nbytes].view(dt).view(spec["shape"])
            views.append((k, t_cpu, spec["shape"], dt))
            cursor += nbytes
        if min_off is not None and max_end > min_off:
            lo_pg = (min_off // PAGE) * PAGE
            hi_pg = ((max_end + PAGE - 1) // PAGE) * PAGE
            try:
                os.posix_fadvise(self.fd, lo_pg, hi_pg - lo_pg, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return views


def _assign_group_to_gpu(
    model: nn.Module,
    views: list[tuple[str, torch.Tensor, list[int], torch.dtype]],
    device: torch.device,
    stream: torch.cuda.Stream | None = None,
    consumer_stream: torch.cuda.Stream | None = None,
) -> None:
    ctx = (
        torch.cuda.stream(stream)
        if stream is not None
        else torch.cuda.stream(torch.cuda.current_stream())
    )
    with ctx:
        for key, t_cpu, shape, src_dt in views:
            parent_path, attr = key.rsplit(".", 1)
            mod = model.get_submodule(parent_path)
            p_old = getattr(mod, attr)
            if list(p_old.shape) != list(shape) or src_dt != source_dtype(key):
                raise ValueError(
                    f"Mismatch for {key}: file=({shape},{src_dt}) vs model=({list(p_old.shape)},{p_old.dtype})"
                )
            t_gpu = torch.empty(shape, dtype=src_dt, device=device)
            t_gpu.copy_(t_cpu, non_blocking=True)
            if t_gpu.dtype != p_old.dtype:
                t_gpu = t_gpu.to(p_old.dtype)
            if consumer_stream is not None and stream is not None:
                t_gpu.record_stream(consumer_stream)
            setattr(mod, attr, nn.Parameter(t_gpu, requires_grad=False))


def _release_group_to_meta(model: nn.Module, keys: list[str]) -> None:
    for key in keys:
        parent_path, attr = key.rsplit(".", 1)
        mod = model.get_submodule(parent_path)
        p = getattr(mod, attr)
        setattr(
            mod,
            attr,
            nn.Parameter(
                torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False
            ),
        )


@torch.inference_mode()
def encode_text_streaming_tp4(
    pipe,
    prompt: str,
    groups: list[dict],
    rank: int,
    device: torch.device,
    root: Path = ROOT,
    target_last_layer: int = TARGET_LAST_LAYER,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Encode prompt + multimodal references with 2-layer double-buffered BF16 Qwen3.5-27B TP-4.

    Requires an ALREADY-initialized 4-rank distributed process group.
    Returns (text_features [L, 5120] bf16 on CPU, timing_stats).
    """
    if __version__ != "5.17.0":
        raise RuntimeError(f"Expected transformers==5.17.0, found {__version__}")
    assert dist.is_initialized() and dist.get_world_size() == 4, (
        "Requires active 4-rank process group"
    )

    t0 = time.perf_counter()
    tp4_dir = root / f"ep4_ready/rank{rank}/text_encoder_tp4"
    st_path = tp4_dir / "model.safetensors"

    # 1. Rank 0 tokenizes + preprocesses reference images, broadcasts input dict to all 4 ranks
    batch = None
    if rank == 0:
        enc = pipe.JointTextEncoder.__new__(pipe.JointTextEncoder)
        enc.device, enc.offload = device, False
        enc.processor = AutoProcessor.from_pretrained(tp4_dir, local_files_only=True)
        inputs_cpu, prompt_start = type(enc)._inputs(enc, prompt, groups)
        batch = (dict(inputs_cpu), prompt_start)
        del enc, inputs_cpu
    batch = pipe.parallel.broadcast_object(batch)
    inputs_raw, prompt_start = batch
    inputs = {
        k: v if k.startswith("pixel_values") else v.to(device)
        for k, v in inputs_raw.items()
        if isinstance(v, torch.Tensor)
    }
    del batch, inputs_raw
    t_prep = time.perf_counter()

    # 2. Build TP-4 meta skeleton + open zero-mmap pread reader
    cfg = Qwen3_5Config.from_pretrained(tp4_dir, local_files_only=True)
    model = build_tp4_meta(cfg, rank, device=device)
    if not 0 <= target_last_layer < cfg.text_config.num_hidden_layers:
        raise ValueError("Invalid target layer")
    with closing(_SafetensorsPreadReader(st_path)) as reader:
        # Partition safetensors keys into phase 1 (embed + visual) and per-layer lists
        embed_visual_keys: list[str] = []
        layer_keys: list[list[str]] = [
            [] for _ in range(cfg.text_config.num_hidden_layers)
        ]
        for k in reader.meta:
            if k == "language_model.embed_tokens.weight" or k.startswith("visual."):
                embed_visual_keys.append(k)
            elif k.startswith("language_model.layers."):
                idx = int(k.split(".")[2])
                layer_keys[idx].append(k)

        needed = {
            k
            for k, _ in model.named_parameters()
            if k.startswith(
                ("visual.", "language_model.embed_tokens.", "language_model.layers.")
            )
        }
        supplied = set(embed_visual_keys).union(*layer_keys)
        if needed != supplied:
            raise ValueError(
                f"Unexpected Qwen partition: {sorted(needed ^ supplied)[:3]}"
            )

        # 3. Phase 1: Load ONLY embed_tokens + visual (~873 MiB/rank), run _embed, then release immediately
        ev_bytes = (
            reader.group_bytes(embed_visual_keys) + len(embed_visual_keys) * 16 + 4096
        )
        ev_pinned = torch.empty(ev_bytes, dtype=torch.uint8, pin_memory=True)
        ev_views = reader.read_group_into_pinned(embed_visual_keys, ev_pinned)
        _assign_group_to_gpu(model, ev_views, device)
        torch.cuda.synchronize()
        del ev_views, ev_pinned

        enc_helper = pipe.JointTextEncoder.__new__(pipe.JointTextEncoder)
        enc_helper.model = model
        enc_helper.device = device
        embeds, positions = enc_helper._embed(inputs)
        del enc_helper

        # Release embed_tokens + visual back to meta BEFORE streaming language layers!
        _release_group_to_meta(model, embed_visual_keys)
        # Free pixel tensors immediately
        attn_mask = inputs["attention_mask"]
        del inputs
        torch.cuda.empty_cache()
        t_embed = time.perf_counter()

        # 4. Prepare exact HF Qwen3_5TextModel masks & 3D RoPE embeddings (matching modeling_qwen3_5.py)
        lm = model.language_model
        pos_ids = positions
        if pos_ids.ndim == 2:
            pos_ids = pos_ids[None, ...].expand(4, pos_ids.shape[0], -1)
        if pos_ids.ndim == 3 and pos_ids.shape[0] == 4:
            text_position_ids = pos_ids[0]
            rope_pos_ids = pos_ids[1:]
        else:
            text_position_ids = None
            rope_pos_ids = pos_ids

        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": embeds,
            "attention_mask": attn_mask,
            "past_key_values": None,
            "position_ids": text_position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        position_embeddings = lm.rotary_emb(embeds, rope_pos_ids)
        hidden_states = embeds
        del embeds, positions, pos_ids, rope_pos_ids

        # 5. Phase 2: 2-layer double-buffered async streaming through layers[0 .. target_last_layer]
        n_run = target_last_layer + 1
        max_layer_bytes = max(
            reader.group_bytes(layer_keys[i]) + len(layer_keys[i]) * 16 + 4096
            for i in range(n_run)
        )
        pinned_slots = [
            torch.empty(max_layer_bytes, dtype=torch.uint8, pin_memory=True),
            torch.empty(max_layer_bytes, dtype=torch.uint8, pin_memory=True),
        ]
        copy_stream = torch.cuda.Stream(device=device)
        compute_stream = torch.cuda.current_stream(device=device)
        copy_events = [torch.cuda.Event(), torch.cuda.Event()]
        slot_used = [False, False]

        with ThreadPoolExecutor(max_workers=1) as io_pool:
            # Prefetch layer 0
            fut = io_pool.submit(
                reader.read_group_into_pinned, layer_keys[0], pinned_slots[0]
            )
            views_cur = fut.result()
            _assign_group_to_gpu(
                model,
                views_cur,
                device,
                stream=copy_stream,
                consumer_stream=compute_stream,
            )
            copy_events[0].record(copy_stream)
            slot_used[0] = True
            del views_cur, fut

            for i in range(n_run):
                slot = i & 1
                nxt_slot = (i + 1) & 1

                # Wait for layer i H2D copy to complete on compute stream
                compute_stream.wait_event(copy_events[slot])

                # Overlap disk read of layer i+1 while GPU computes layer i!
                nxt_fut = None
                if i + 1 < n_run:
                    if slot_used[nxt_slot]:
                        copy_events[nxt_slot].synchronize()
                    nxt_fut = io_pool.submit(
                        reader.read_group_into_pinned,
                        layer_keys[i + 1],
                        pinned_slots[nxt_slot],
                    )

                # Run decoder layer i (exact HF Qwen3_5DecoderLayer.forward with TP-4 hooks!)
                layer_mod = lm.layers[i]
                hidden_states = layer_mod(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping[lm.config.layer_types[i]],
                    position_ids=text_position_ids,
                    past_key_values=None,
                    use_cache=False,
                )

                # Start layer i+1 H2D copy as soon as disk read completes
                if nxt_fut is not None:
                    views_nxt = nxt_fut.result()
                    _assign_group_to_gpu(
                        model,
                        views_nxt,
                        device,
                        stream=copy_stream,
                        consumer_stream=compute_stream,
                    )
                    copy_events[nxt_slot].record(copy_stream)
                    slot_used[nxt_slot] = True
                    del views_nxt, nxt_fut

                # Release layer i GPU weights immediately after compute uses them
                _release_group_to_meta(model, layer_keys[i])

        torch.cuda.synchronize()

    feature = (
        hidden_states[0, prompt_start:]
        .to(device="cpu", dtype=torch.bfloat16)
        .contiguous()
    )
    del (
        hidden_states,
        position_embeddings,
        causal_mask_mapping,
        attn_mask,
        text_position_ids,
    )
    del pinned_slots, model
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()

    if not torch.isfinite(feature).all():
        raise ValueError("Streaming Qwen returned nonfinite text features")

    t_end = time.perf_counter()
    stats = {
        "prep_s": round(t_prep - t0, 3),
        "embed_s": round(t_embed - t_prep, 3),
        "stream_layers_s": round(t_end - t_embed, 3),
        "total_qwen_s": round(t_end - t0, 3),
        "layers_run": n_run,
    }
    return feature, stats


@torch.no_grad()
def encode_media_encoder_only(
    pipe, request, text: torch.Tensor, device: torch.device, root: Path = ROOT
) -> dict[str, Any]:
    """Rank-0 media encoding using encoder-only Wan2.2_VAE (~0.41 GiB weights instead of 2.63 GiB)."""
    from inference.model.vae2_2 import WanVAE_

    runner = pipe.Magi2Pipeline.__new__(pipe.Magi2Pipeline)
    runner.device = device
    runner.text_encoder = SimpleNamespace(encode=lambda prompt, groups: text)
    images, videos, audios, _ = pipe.split_groups(request.reference_groups)

    vae_holder = None
    if request.image or images or videos:
        # Load ONLY encoder + conv1 (~0.41 GiB FP32) instead of full 2.63 GiB Wan2.2_VAE!
        vae_path = root / "vae/Wan2.2_VAE.pth"
        sd_full = torch.load(str(vae_path), map_location="cpu", weights_only=True)
        enc_sd = {
            k: v for k, v in sd_full.items() if k.startswith(("encoder.", "conv1."))
        }
        del sd_full
        with torch.device("meta"):
            vae_model = WanVAE_(
                dim=160,
                dec_dim=256,
                z_dim=48,
                dim_mult=[1, 2, 4, 4],
                num_res_blocks=2,
                attn_scales=[],
                temporal_downsample=[False, True, True],
                dropout=0.0,
            )
        missing, extra = vae_model.load_state_dict(enc_sd, strict=False, assign=True)
        if extra or any(k.startswith(("encoder.", "conv1.")) for k in missing):
            raise ValueError("Incomplete Wan encoder state")
        del enc_sd
        vae_model.encoder.to(device=device, dtype=torch.float32).eval().requires_grad_(
            False
        )
        vae_model.conv1.to(device=device, dtype=torch.float32).eval().requires_grad_(
            False
        )
        # Drop meta decoder/conv2 references
        vae_model.decoder = nn.Identity()
        vae_model.conv2 = nn.Identity()
        mean = torch.tensor(
            [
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
            ],
            dtype=torch.float32,
            device=device,
        )
        std = torch.tensor(
            [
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
            ],
            dtype=torch.float32,
            device=device,
        )
        scale = [mean, 1.0 / std]

        class _EncWrapper:
            def encode(self, x):
                return vae_model.encode(x, scale)

        runner.vae = _EncWrapper()
        vae_holder = vae_model
        with open(vae_path, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    if audios:
        runner.audio_vae = pipe.AudioVAE(
            root / "ear_vae", root / "base/audio_latent_stats.safetensors", device
        )

    cond = runner._encode_conditions(
        request, *pipe.SIZES[request.resolution][request.aspect_ratio]
    )
    cond["request"] = asdict(request)
    if vae_holder is not None:
        del vae_model, _EncWrapper, scale, mean, std
    del runner, vae_holder
    gc.collect()
    torch.cuda.empty_cache()
    return cond
