"""Single-process resident MAGI-2 runner for four NVIDIA GB10 nodes.

Runs Stage A (2-layer streaming BF16 Qwen3.5-27B TP-4 + encoder-only Wan2.2 VAE),
Stage B (4-node bit-exact dense weight sharding + fused W4A16 MoE + multimodal-protected
sparse Triton attention + Log-SNR secant MagCache), and Stage C (4-node SP-4 FP32
Wan2.2 VAE strip decoding + rank-0 EAR-VAE audio mux) inside one persistent NCCL world
with zero subprocess restarts and zero Stage B/C weight reloads.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace


def _clean(torch_mod, dist_mod) -> None:
    torch_mod.cuda.synchronize()
    gc.collect()
    torch_mod.cuda.empty_cache()
    if hasattr(torch_mod, "accelerator") and hasattr(torch_mod.accelerator, "empty_host_cache"):
        torch_mod.accelerator.empty_host_cache()
    dist_mod.barrier()
    torch_mod.cuda.synchronize()


def _fingerprint(net) -> tuple[tuple[int, int], ...]:
    book = getattr(net, "_shard_book", None)
    if book is not None:
        return tuple((x.data_ptr(), x.nbytes) for x in book.owned(net))
    return tuple((x.data_ptr(), x.nbytes) for x in (*net.parameters(), *net.buffers()))


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _load_request(args: argparse.Namespace, pipe_mod):
    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    prompt = raw["prompt"]
    groups = pipe_mod.parse_groups(json.dumps(raw.get("reference_groups", [])))
    resolution = args.resolution or raw.get("resolution", "540p")
    aspect = args.aspect or raw.get("aspect_ratio", "9:16")
    seconds = float(args.seconds if args.seconds is not None else raw.get("seconds", 5.0))
    fps = float(args.fps if args.fps is not None else raw.get("fps", 12.5 if seconds >= 10 else 25.0))
    seed = int(args.seed if args.seed is not None else raw.get("seed", 121))
    image = str(Path(args.image).expanduser().resolve()) if args.image else raw.get("image")
    return pipe_mod.Request(
        prompt=prompt,
        image=image,
        reference_groups=groups,
        seconds=seconds,
        resolution=resolution,
        aspect_ratio=aspect,
        fps=fps,
        seed=seed,
        enhance_prompt=False,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Single-process resident MAGI-2 inference on 4xGB10")
    ap.add_argument("--config", required=True, help="JSON request config (prompt, resolution, seconds, etc.)")
    ap.add_argument("--image", default=None, help="Optional first-frame PNG/JPG path (rank 0 only)")
    ap.add_argument("--run-dir", required=True, help="Output directory for receipts, timings and video")
    ap.add_argument("--resolution", choices=("540p", "720p"), default=None)
    ap.add_argument("--aspect", choices=("9:16", "16:9"), default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--shard-dense", action="store_true", default=True, help="Shard replicated dense weights across 4 ranks (default)")
    ap.add_argument("--no-shard-dense", dest="shard_dense", action="store_false")
    ap.add_argument("--split-dtype", choices=("bf16", "mxfp8"), default="bf16")
    ap.add_argument("--keep-frac", type=float, default=0.30, help="Block-sparse KV retention fraction")
    ap.add_argument("--dense-steps", type=int, nargs="*", default=[0, 1, 2, 3, 15])
    ap.add_argument("--protect-all-refs", action="store_true", default=False)
    ap.add_argument("--cache-steps", type=int, nargs="*", default=[6, 8, 10, 12], help="Allowed isolated MagCache skip steps (empty disables)")
    ap.add_argument("--cache-thresh", type=float, default=0.11)
    ap.add_argument("--limit", type=int, default=16, help="Number of denoising steps to execute (1..16)")
    ap.add_argument("--loudnorm", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not (0.0 < args.keep_frac <= 1.0):
        raise ValueError("--keep-frac must be in (0, 1]")
    if not (1 <= args.limit <= 16):
        raise ValueError("--limit must be in [1, 16]")

    cfg_path = Path(args.config).expanduser().resolve()
    out_dir = Path(args.run_dir).expanduser().resolve()
    if args.dry_run:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        resolution = args.resolution or raw.get("resolution", "540p")
        aspect = args.aspect or raw.get("aspect_ratio", "9:16")
        seconds = float(args.seconds if args.seconds is not None else raw.get("seconds", 5.0))
        fps = float(args.fps if args.fps is not None else raw.get("fps", 12.5 if seconds >= 10 else 25.0))
        summary = {
            "mode": "unified_resident",
            "config": str(cfg_path),
            "image": str(Path(args.image).expanduser().resolve()) if args.image else raw.get("image"),
            "run_dir": str(out_dir),
            "resolution": resolution,
            "aspect": aspect,
            "seconds": seconds,
            "fps": fps,
            "shard_dense": args.shard_dense,
            "split_dtype": args.split_dtype,
            "keep_frac": args.keep_frac,
            "dense_steps": list(args.dense_steps),
            "protect_all_refs": args.protect_all_refs,
            "cache_steps": list(args.cache_steps),
            "cache_thresh": args.cache_thresh,
            "limit": args.limit,
        }
        print(json.dumps(summary, indent=2))
        return

    # Defer GPU/distributed/upstream imports so --dry-run works on CPU-only hosts.
    import torch
    import torch.distributed as dist

    from magi2_gb10.paths import MODEL
    from magi2_gb10.runtime import cx7_ring
    from magi2_gb10.runtime import flow
    from magi2_gb10.runtime import sm121_magi2_modules as sm
    from magi2_gb10.runtime.magcache import MagCacheConfig, MagCacheState
    from magi2_gb10.runtime.sparse_attn_sm121 import SparseConfig, SparsePlan
    from magi2_gb10.runtime.stage_b_dit_ep4 import geometry
    from magi2_gb10.runtime.stage_c_decode import mux
    from magi2_gb10.runtime.stage_c_sp4_decode import decode_video_sp4
    from magi2_gb10.runtime.step_profile import StepProfile
    from magi2_gb10.runtime.streaming_qwen_tp4 import (
        encode_media_encoder_only,
        encode_text_streaming_tp4,
    )
    from magi2_gb10.runtime.telemetry import Trace
    from inference.infra import parallel
    from inference.pipeline import pipeline as pipe

    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        raise RuntimeError("unified_resident requires WORLD_SIZE=4 across four GB10 nodes")

    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    cx7_ring.install(parallel)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda:0"))
    device = parallel.init_distributed()
    rank = parallel.rank()
    out_dir.mkdir(parents=True, exist_ok=True)

    root = MODEL
    ec = sm.load_config(str(root / f"ep4_ready/rank{rank}/base/config.json")).evaluation_config
    trace = Trace(rank, path=out_dir / f"uma-rank{rank}.json")

    # 1. Load persistent resident DiT once
    trace.begin("load")
    net = sm.load(
        root / f"ep4_ready/rank{rank}",
        rank,
        args.split_dtype,
        "w4a16",
        False,
        device,
        dense_mxfp8=False,
        local_router=True,
        fused=True,
        indirect=False,
        shard_dense=args.shard_dense,
    )
    _clean(torch, dist)
    trace.end()
    trace.idle()
    fp_load = _fingerprint(net)

    # 2. Same-process Stage A: 2-layer streaming BF16 Qwen3.5-27B TP-4 + encoder-only Wan2.2 VAE
    trace.begin("stage_a")
    req = _load_request(args, pipe) if rank == 0 else None
    text, a_stats = encode_text_streaming_tp4(
        pipe,
        req.prompt if req else "",
        req.reference_groups if req else [],
        rank,
        device,
        root=root,
    )
    cond = None
    if rank == 0:
        t_m = time.perf_counter()
        cond = encode_media_encoder_only(pipe, req, text, device, root=root)
        a_stats["media_s"] = round(time.perf_counter() - t_m, 3)
        _save_json(out_dir / "stage_a.json", a_stats)
    del text
    cond = parallel.broadcast_object(cond)
    _clean(torch, dist)
    trace.end()
    trace.idle()

    # 3. Same-process Stage B: 16-step denoising with multimodal-protected sparse attention + MagCache
    policy = SparseConfig(
        enabled=args.keep_frac < 1.0,
        keep_frac=args.keep_frac,
        dense_steps=tuple(args.dense_steps),
        protect_all_refs=args.protect_all_refs,
    )
    cache_steps = tuple(args.cache_steps)
    cache_cfg = MagCacheConfig(
        enabled=bool(cache_steps),
        thresh=args.cache_thresh,
        max_skips=min(4, len(cache_steps)),
        allowed_steps=cache_steps,
    )
    geom_args = SimpleNamespace(
        resolution=cond["request"]["resolution"],
        aspect=cond["request"]["aspect_ratio"],
        fps=float(cond["request"]["fps"]),
        seconds=float(cond["request"]["seconds"]),
        seed=int(cond["request"]["seed"]),
    )
    trace.begin("stage_b")
    seq, video, audio = geometry(cond, ec, geom_args, device)
    plan = SparsePlan.from_sequence(seq, policy)
    first = cond["first_frame"].to(device)
    cache = MagCacheState(cache_cfg)
    net._magcache = cache if cache_cfg.enabled else None
    net._sparse_plan = plan
    profile = StepProfile(net, parallel, sm.mag)

    step_records = []
    orig_forward = seq.forward
    t0 = time.perf_counter()

    def _timed_forward(*fa, **fkw):
        idx = len(step_records)
        if idx and geom_args.resolution == "720p":
            torch.cuda.empty_cache()
        s_t0 = time.perf_counter()
        out = orig_forward(*fa, **fkw)
        torch.cuda.synchronize()
        el = time.perf_counter() - s_t0
        rec = {"step": idx, "elapsed_s": el, **profile.report()}
        if cache_cfg.enabled and cache.history:
            rec["skipped"] = cache.history[-1]["skipped"]
        else:
            rec["skipped"] = False
        rec["sparse"] = policy.enabled and idx not in policy.dense_steps
        step_records.append(rec)
        if rank == 0:
            print(
                f"STEP {idx + 1} {el:.3f} s sparse={rec['sparse']} skip={rec['skipped']}",
                flush=True,
            )
        return out

    seq.forward = _timed_forward
    video, audio = flow.run(
        net,
        seq,
        video,
        audio,
        first,
        16,
        ec.shift,
        ec.audio_shift,
        cache,
        args.limit,
    )
    denoise_s = time.perf_counter() - t0
    profile.close()
    video_cpu = video.detach().cpu() if rank == 0 else None
    audio_cpu = audio.detach().cpu() if rank == 0 else None
    del video, audio, first, seq, plan, cache
    net._magcache = None
    net._sparse_plan = None
    _clean(torch, dist)
    trace.end()
    trace.idle()

    if _fingerprint(net) != fp_load:
        raise RuntimeError("Resident DiT parameter pointers changed during Stage B")

    _save_json(
        out_dir / f"timings-rank{rank}.json",
        {
            "denoise_s": denoise_s,
            "steps": step_records,
            "sparse": asdict(policy),
            "cache": asdict(cache_cfg),
            "request": cond["request"],
        },
    )

    # 4. Same-process Stage C: 4-node SP-4 Wan2.2 VAE FP32 strip decode + rank-0 EAR-VAE audio
    if args.limit == 16:
        trace.begin("stage_c")
        frames, c_stats = decode_video_sp4(
            video_cpu, rank, device, root / "vae/Wan2.2_VAE.pth", tail_dup=0
        )
        if rank == 0:
            audio_vae = pipe.AudioVAE(
                root / "ear_vae", root / "base/audio_latent_stats.safetensors", device
            )
            wav = audio_vae.decode(audio_cpu.to(device)).cpu()
            del audio_vae
            out_mp4 = out_dir / "output.mp4"
            mux(frames, wav, geom_args.fps, out_mp4, loudnorm=args.loudnorm)
            c_stats["output_mp4"] = str(out_mp4)
            c_stats["output_sha256"] = hashlib.sha256(out_mp4.read_bytes()).hexdigest()
            _save_json(out_dir / "stage_c.json", c_stats)
            del frames, wav
        _clean(torch, dist)
        trace.end()
        trace.idle()
        if _fingerprint(net) != fp_load:
            raise RuntimeError("Resident DiT parameter pointers changed during Stage C")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
