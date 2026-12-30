"""Single-process resident MAGI-2 runner for four NVIDIA GB10 nodes.

Runs Stage A (2-layer streaming BF16 Qwen3.5-27B TP-4 + encoder-only Wan2.2 VAE),
Stage B (4-node bit-exact dense weight sharding + fused W4A16 MoE + multimodal-protected
sparse Triton attention + Log-SNR secant MagCache), and Stage C (4-node SP-4 FP32
Wan2.2 VAE strip decoding + rank-0 EAR-VAE stereo audio mux) inside one persistent NCCL
world with zero subprocess restarts, zero Stage B/C weight reloads, and strict runtime
acceptance checks.
"""

from __future__ import annotations

import argparse
from collections import Counter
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


def _verify_all(torch_mod, dist_mod, ok: bool, label: str, device) -> None:
    err = torch_mod.tensor(int(not ok), device=device, dtype=torch_mod.int32)
    dist_mod.all_reduce(err, op=dist_mod.ReduceOp.MAX)
    if err.item():
        raise RuntimeError(label)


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


def resolve_request_spec(args: argparse.Namespace) -> dict:
    """Resolve JSON request fields plus CLI overrides without requiring GPU imports."""
    cfg_path = Path(args.config).expanduser().resolve()
    raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    resolution = args.resolution or raw.get("resolution", "540p")
    aspect = args.aspect or raw.get("aspect_ratio", "9:16")
    seconds = float(args.seconds if args.seconds is not None else raw.get("seconds", 5.0))
    fps = float(args.fps if args.fps is not None else raw.get("fps", 12.5 if seconds >= 10 else 25.0))
    seed = int(args.seed if args.seed is not None else raw.get("seed", 121))

    image_raw = args.image
    if not image_raw:
        if raw.get("image"):
            image_raw = raw["image"]
        elif isinstance(raw.get("images"), dict) and raw["images"].get(aspect):
            image_raw = raw["images"][aspect]

    image_resolved = None
    if image_raw:
        img_path = Path(image_raw).expanduser()
        if not img_path.is_absolute():
            repo_root = Path(__file__).resolve().parents[3]
            cand_repo = (repo_root / img_path).resolve()
            cand_cfg = (cfg_path.parent / img_path).resolve()
            img_path = cand_repo if cand_repo.exists() else (cand_cfg if cand_cfg.exists() else cand_repo)
        image_resolved = str(img_path.resolve())

    return {
        "config": str(cfg_path),
        "prompt": raw["prompt"],
        "reference_groups": raw.get("reference_groups", []),
        "image": image_resolved,
        "resolution": resolution,
        "aspect_ratio": aspect,
        "seconds": seconds,
        "fps": fps,
        "seed": seed,
    }


def _compute_tail_dup(fps: float, native_frames: int, seconds: float, trim_tail_dup: bool, pipe_mod) -> int:
    if trim_tail_dup:
        return 0
    target = round(seconds * fps)
    if native_frames >= target:
        return 0
    if hasattr(pipe_mod, "tail_frames"):
        return int(pipe_mod.tail_frames(fps))
    return 1 if fps == 25.0 else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Single-process resident MAGI-2 inference on 4xGB10")
    ap.add_argument("--config", required=True, help="JSON request config (prompt, resolution, seconds, etc.)")
    ap.add_argument(
        "--image", default=None, help="First-frame PNG/JPG path (overrides config image/images[aspect])"
    )
    ap.add_argument("--run-dir", required=True, help="New output directory for receipts, timings and video")
    ap.add_argument("--resolution", choices=("540p", "720p"), default=None)
    ap.add_argument("--aspect", choices=("9:16", "16:9"), default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--shard-dense",
        action="store_true",
        default=True,
        help="Shard replicated dense weights across 4 ranks (default)",
    )
    ap.add_argument("--no-shard-dense", dest="shard_dense", action="store_false")
    ap.add_argument("--split-dtype", choices=("bf16", "mxfp8"), default="bf16")
    ap.add_argument("--profile", choices=("v1.1", "v1.0"), default="v1.1")
    ap.add_argument("--attn-backend", choices=("sage", "bf16"), default=None)
    ap.add_argument("--sparse-backend", choices=("c1", "bf16"), default=None)
    keep = ap.add_mutually_exclusive_group()
    keep.add_argument(
        "--keep-frac",
        type=float,
        default=0.30,
        help="Requested fraction, raised when mandatory coverage needs more blocks",
    )
    keep.add_argument("--no-sparse", action="store_true", help="Force dense BF16 on every attention layer")
    ap.add_argument("--exact-steps", type=int, nargs="+", default=[0, 1, 15])
    ap.add_argument(
        "--probe-start",
        type=int,
        default=0,
        help="Execute this many real prefix steps before the measured --limit window",
    )
    ap.add_argument(
        "--audit-selection",
        action="store_true",
        help="Verify actual per-head selections at the first sparse layer 2",
    )
    ap.add_argument(
        "--dense-steps", "--dense", dest="dense_steps", type=int, nargs="+", default=[0, 1, 2, 3, 15]
    )
    refs = ap.add_mutually_exclusive_group()
    refs.add_argument("--protect-all-refs", action="store_true")
    refs.add_argument(
        "--protect-id-refs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep up to two leading portrait references for all video queries",
    )
    ap.add_argument(
        "--cache-steps",
        type=int,
        nargs="*",
        default=None,
        help="Allowed isolated MagCache skip steps (empty disables)",
    )
    ap.add_argument("--cache-thresh", type=float, default=0.11)
    ap.add_argument("--limit", type=int, default=16, help="Number of denoising steps to execute (1..16)")
    ap.add_argument(
        "--decode-probe",
        action="store_true",
        default=False,
        help="Run Stage C decode check during partial (--limit < 16) probes",
    )
    ap.add_argument(
        "--trim-tail-dup",
        action="store_true",
        default=False,
        help="Disable 25 fps tail-frame duplication when native frames < target",
    )
    ap.add_argument(
        "--replace-frame0",
        action="store_true",
        default=True,
        help="Replace decoded frame 0 with exact Lanczos RGB anchor (default)",
    )
    ap.add_argument("--no-replace-frame0", dest="replace_frame0", action="store_false")
    ap.add_argument("--loudnorm", action="store_true", default=False)
    ap.add_argument(
        "--allow-swap",
        action="store_true",
        default=False,
        help="Allow non-zero host swap-out deltas instead of failing",
    )
    ap.add_argument("--dry-run", action="store_true", default=False)
    args = ap.parse_args(argv)
    legacy = args.profile == "v1.0"
    if args.no_sparse:
        args.keep_frac = 1.0
    if args.keep_frac == 1.0:
        args.attn_backend = args.sparse_backend = "bf16"
    if args.attn_backend is None:
        args.attn_backend = "bf16" if legacy else "sage"
    if args.sparse_backend is None:
        args.sparse_backend = "bf16" if legacy else "c1"
    if args.protect_id_refs is None:
        args.protect_id_refs = not legacy and not args.protect_all_refs and args.keep_frac < 1.0
    if args.cache_steps is None:
        args.cache_steps = [6, 8, 10, 12] if legacy else [6, 8, 10]
    if legacy and (args.protect_id_refs or args.attn_backend != "bf16" or args.sparse_backend != "bf16"):
        ap.error("The v1.0 profile requires the original BF16 attention policy")
    return args


def _validate_args(args: argparse.Namespace, spec: dict) -> None:
    if not (0.0 < args.keep_frac <= 1.0):
        raise ValueError("--keep-frac must be in (0, 1]")
    if not (1 <= args.limit <= 16):
        raise ValueError("--limit must be in [1, 16]")
    if args.probe_start < 0 or (args.probe_start and args.probe_start + args.limit >= 16):
        raise ValueError("A probe window must end before the complete sixteen-step run")
    for label, values in [
        ("exact", args.exact_steps),
        ("dense", args.dense_steps),
        ("cache", args.cache_steps),
    ]:
        if len(set(values)) != len(values) or not set(values).issubset(range(16)):
            raise ValueError(f"Invalid or duplicate {label} step")
    if args.limit == 16 and not {0, 1, 15}.issubset(args.dense_steps):
        raise ValueError("Full runs require dense steps 0, 1 and 15")
    if args.profile == "v1.1" and not {0, 1, 15}.issubset(args.exact_steps):
        raise ValueError("Preserve exact steps 0, 1 and 15 on the v1.1 dense path")
    if not 0 <= args.cache_thresh < 1:
        raise ValueError("Cache threshold must be in [0,1)")
    if args.profile == "v1.1" and not set(args.cache_steps).issubset({6, 8, 10}):
        raise ValueError("Only isolated cache steps 6, 8 and 10 passed the v1.1 policy")
    if args.profile == "v1.0" and (
        len(args.cache_steps) > 4 or not set(args.cache_steps).issubset(range(4, 14))
    ):
        raise ValueError("Use at most four isolated middle skips in v1.0")
    if args.shard_dense and args.split_dtype != "bf16":
        raise ValueError("--shard-dense requires --split-dtype bf16")
    if any(i in args.dense_steps for i in args.cache_steps):
        raise ValueError("Protected dense steps cannot also be in --cache-steps")
    if any(i + 1 in args.cache_steps for i in args.cache_steps):
        raise ValueError("Consecutive skips are disallowed in --cache-steps")
    if not spec["image"]:
        raise ValueError("I2AV anchor image is required (--image or config image/images[aspect])")


def _load_runtime_deps() -> dict:
    # CRITICAL: Install the FlashAttention adapter via sm121_magi2_modules BEFORE
    # importing flow, stage_b_dit_ep4, stage_c_decode, or upstream inference.* modules.
    import numpy as np
    from PIL import Image
    import torch
    import torch.distributed as dist

    from magi2_gb10.paths import MODEL
    from magi2_gb10.runtime import sm121_magi2_modules as sm
    from magi2_gb10.runtime import cx7_ring
    from magi2_gb10.runtime import flow
    from magi2_gb10.runtime import stream_load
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

    return {
        "np": np,
        "Image": Image,
        "torch": torch,
        "dist": dist,
        "MODEL": MODEL,
        "sm": sm,
        "cx7_ring": cx7_ring,
        "flow": flow,
        "stream_load": stream_load,
        "MagCacheConfig": MagCacheConfig,
        "MagCacheState": MagCacheState,
        "SparseConfig": SparseConfig,
        "SparsePlan": SparsePlan,
        "geometry": geometry,
        "mux": mux,
        "decode_video_sp4": decode_video_sp4,
        "StepProfile": StepProfile,
        "encode_media_encoder_only": encode_media_encoder_only,
        "encode_text_streaming_tp4": encode_text_streaming_tp4,
        "Trace": Trace,
        "parallel": parallel,
        "pipe": pipe,
    }


def run_resident(args: argparse.Namespace, deps: dict | None = None) -> dict:
    """Execute the single-process resident pipeline (testable with injected deps)."""
    spec = resolve_request_spec(args)
    _validate_args(args, spec)
    out_dir = Path(args.run_dir).expanduser().resolve()

    if args.dry_run:
        summary = {
            "mode": "unified_resident",
            "profile": args.profile,
            "attn_backend": args.attn_backend,
            "sparse_backend": args.sparse_backend,
            "exact_steps": args.exact_steps,
            "protect_id_refs": args.protect_id_refs,
            "probe_start": args.probe_start,
            "measured_indices": list(range(args.probe_start, args.probe_start + args.limit)),
            "audit_selection": args.audit_selection,
            "config": spec["config"],
            "image": spec["image"],
            "run_dir": str(out_dir),
            "resolution": spec["resolution"],
            "aspect": spec["aspect_ratio"],
            "seconds": spec["seconds"],
            "fps": spec["fps"],
            "seed": spec["seed"],
            "shard_dense": args.shard_dense,
            "split_dtype": args.split_dtype,
            "keep_frac": args.keep_frac,
            "dense_steps": list(args.dense_steps),
            "protect_all_refs": args.protect_all_refs,
            "cache_steps": list(args.cache_steps),
            "cache_thresh": args.cache_thresh,
            "limit": args.limit,
            "decode_probe": args.decode_probe,
            "trim_tail_dup": args.trim_tail_dup,
            "replace_frame0": args.replace_frame0,
        }
        print(json.dumps(summary, indent=2))
        return summary

    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        raise RuntimeError("unified_resident requires WORLD_SIZE=4 across four GB10 nodes")

    d = _load_runtime_deps() if deps is None else deps
    np = d["np"]
    Image = d["Image"]
    torch = d["torch"]
    dist = d["dist"]
    root = d["MODEL"]
    sm = d["sm"]
    cx7_ring = d["cx7_ring"]
    flow = d["flow"]
    stream_load = d["stream_load"]
    MagCacheConfig = d["MagCacheConfig"]
    MagCacheState = d["MagCacheState"]
    SparseConfig = d["SparseConfig"]
    SparsePlan = d["SparsePlan"]
    geometry = d["geometry"]
    mux = d["mux"]
    decode_video_sp4 = d["decode_video_sp4"]
    StepProfile = d["StepProfile"]
    encode_media_encoder_only = d["encode_media_encoder_only"]
    encode_text_streaming_tp4 = d["encode_text_streaming_tp4"]
    Trace = d["Trace"]
    parallel = d["parallel"]
    pipe = d["pipe"]

    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    cx7_ring.install(parallel)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda:0"))
    device = parallel.init_distributed()
    rank = parallel.rank()
    if (
        deps is None
        and args.attn_backend == "sage"
        and any(i < args.probe_start + args.limit and i not in args.exact_steps for i in args.dense_steps)
    ):
        # Check the called API before loading the persistent weights. All ranks
        # must participate even if only one installation is incomplete.
        try:
            from sageattention import sageattn_qk_int8_pv_fp8_cuda

            present = callable(sageattn_qk_int8_pv_fp8_cuda)
        except Exception as exc:
            print(f"SageAttention import failed on rank {rank}: {exc}", flush=True)
            present = False
        try:
            _verify_all(torch, dist, present, "Install SageAttention 2.2.0 or choose --profile v1.0", device)
        except Exception:
            dist.destroy_process_group()
            raise

    # Refuse reusing an existing non-empty run directory and verify rank-0 anchor before loading 69 GiB.
    dir_ok = not (out_dir.exists() and any(out_dir.iterdir()))
    _verify_all(torch, dist, dir_ok, f"Refusing to reuse non-empty run directory: {out_dir}", device)
    img_ok = True if rank != 0 else Path(spec["image"]).is_file()
    _verify_all(torch, dist, img_ok, f"Missing first-frame anchor image on rank 0: {spec['image']}", device)
    out_dir.mkdir(parents=True, exist_ok=True)

    ec = sm.load_config(str(root / f"ep4_ready/rank{rank}/base/config.json")).evaluation_config
    trace = Trace(rank, path=out_dir / f"uma-rank{rank}.json")

    def _check_swap(stage_name: str) -> None:
        if args.allow_swap:
            return
        no_swap = trace.job["hot_idle"]["pswpout"] == trace.data["initial"]["pswpout"]
        _verify_all(torch, dist, no_swap, f"Host swap-out detected during {stage_name}", device)

    try:
        # 1. Load persistent resident DiT once and bind fused sharded forward.
        trace.begin("load")
        stream_load.advise_magi(root)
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
            indirect=True,
            shard_dense=args.shard_dense,
        )
        net.fast_norm = args.profile == "v1.1"
        for expert in net.modules():
            if isinstance(expert, sm.EP):
                expert.legacy = not net.fast_norm
        net.forward = sm.p0.transformer_forward.__get__(net)
        _clean(torch, dist)
        trace.end()
        trace.idle()
        _check_swap("load")
        fp_load = _fingerprint(net)

        # 2. Same-process Stage A: 2-layer streaming BF16 Qwen3.5-27B TP-4 + encoder-only Wan2.2 VAE
        trace.begin("stage_a")
        req = None
        if rank == 0:
            groups = pipe.parse_groups(json.dumps(spec["reference_groups"]))
            req = pipe.Request(
                prompt=spec["prompt"],
                image=spec["image"],
                reference_groups=groups,
                seconds=spec["seconds"],
                resolution=spec["resolution"],
                aspect_ratio=spec["aspect_ratio"],
                fps=spec["fps"],
                seed=spec["seed"],
                enhance_prompt=False,
            )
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
        _check_swap("stage_a")
        if _fingerprint(net) != fp_load:
            raise RuntimeError("Resident DiT parameter pointers changed during Stage A")

        # 3. Same-process Stage B: 16-step denoising with multimodal-protected sparse attention + MagCache
        policy = SparseConfig(
            enabled=args.keep_frac < 1.0,
            keep_frac=args.keep_frac,
            dense_steps=tuple(args.dense_steps),
            protect_all_refs=args.protect_all_refs,
            protect_id_refs=args.protect_id_refs,
            backend=args.attn_backend,
            sparse_backend=args.sparse_backend,
            exact_steps=tuple(args.exact_steps),
        )
        stop = args.probe_start + args.limit
        # Never finish a partial probe on a replay with pending feedback.
        cache_steps = tuple(step for step in args.cache_steps if step + 1 < stop)
        cache_cfg = MagCacheConfig(
            enabled=bool(cache_steps) or args.limit < 16,
            pressure_test=args.limit < 16,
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
        plan.audit_selection = args.audit_selection and plan.cfg.enabled
        first = cond["first_frame"].to(device)
        if first.shape != video[:, :1].shape:
            raise ValueError("First-frame latent shape mismatch")
        cache = MagCacheState(cache_cfg)
        net._magcache = cache if cache_cfg.enabled else None
        net._sparse_plan = plan
        ep = [m for m in net.modules() if isinstance(m, sm.EP)]
        if len(ep) != 36:
            raise RuntimeError(f"Expected 36 EP MoE modules, found {len(ep)}")
        profile = StepProfile(net, parallel, sm.mag)

        step_records = []
        t0 = time.perf_counter()

        def _timed_net(*fa, **fkw):
            idx = len(step_records)
            if idx and geom_args.resolution == "720p":
                torch.cuda.empty_cache()
            plan.step = cache.step = idx
            plan.calls.clear()
            plan.bounded_calls.clear()
            for m in ep:
                m.step = idx
            s_t0 = time.perf_counter()
            out = net(*fa, **fkw)
            _verify_all(torch, dist, bool(torch.isfinite(out).all().item()), "Nonfinite velocity", device)
            torch.cuda.synchronize()
            el = time.perf_counter() - s_t0
            metrics = profile.report()
            skip = bool(cache_cfg.enabled and cache.history and cache.history[-1]["skipped"])
            book = getattr(net, "_shard_book", None)
            if book is not None:
                metrics.update(book.timings(skip))
                metrics["activation_comm_ms"] = metrics["comm_ms"]
                metrics["comm_ms"] += metrics["weight_gather_ms"]
            expected_calls = 2 if skip else 40
            if (
                metrics.get("attention_calls") != expected_calls
                or metrics.get("flash_calls") != expected_calls
            ):
                raise RuntimeError(f"Unexpected attention call count on step {idx}: {metrics}")
            expected_layers = [0, 39] if skip else list(range(40))
            if [layer for layer, _ in plan.calls] != expected_layers:
                raise RuntimeError("Unexpected attention layer order")
            kinds = dict(Counter(kind for _, kind in plan.calls))
            protected = [k for k, kind in plan.calls if kind == "dense_bf16"]
            if kinds.get("dense_sage") and (skip or kinds["dense_sage"] != 36 or protected != [0, 1, 38, 39]):
                raise RuntimeError("Sage reached an unapproved layer")
            if (
                not skip
                and args.attn_backend == "sage"
                and plan.cfg.enabled
                and idx in args.dense_steps
                and idx not in args.exact_steps
            ):
                if kinds != {"dense_sage": 36, "dense_bf16": 4}:
                    raise RuntimeError("Incomplete Sage dense-layer coverage")
            if len(plan.bounded_calls) != kinds.get("sparse_c1", 0):
                raise RuntimeError("Missing sparse range check")
            rec = {
                "step": idx,
                "measured": idx >= args.probe_start,
                "attention_kinds": kinds,
                "protected_layers": protected,
                "bounded_calls": plan.bounded_calls.copy(),
                "elapsed_s": el,
                "skipped": skip,
                "sparse": bool(plan.is_sparse_step()),
                **metrics,
            }
            step_records.append(rec)
            if rank == 0:
                print(
                    f"STEP {idx + 1} {el:.3f} s sparse={rec['sparse']} skip={rec['skipped']}",
                    flush=True,
                )
            return out

        try:
            video, audio = flow.run(
                _timed_net,
                seq,
                video=video,
                audio=audio,
                first_frame=first,
                steps=16,
                video_shift=ec.shift,
                audio_shift=ec.audio_shift,
                cache=cache,
                limit=stop,
            )
            torch.cuda.synchronize()
            denoise_s = time.perf_counter() - t0
            first_exact = bool(torch.equal(video[:, :1], first.to(video)))
            finite_ok = bool(torch.isfinite(video).all() and torch.isfinite(audio).all())
            _verify_all(
                torch,
                dist,
                len(step_records) == stop and first_exact and finite_ok,
                "Invalid final latents",
                device,
            )
            video_cpu = video.detach().cpu()
            audio_cpu = audio.detach().cpu()
            h = hashlib.sha256()
            components = {}
            for label, tensor in (("video", video_cpu), ("audio", audio_cpu)):
                payload = tensor.contiguous().view(torch.uint8).numpy().tobytes()
                h.update(payload)
                components[label + "_sha256"] = hashlib.sha256(payload).hexdigest()
                del payload
            latents_sha256 = h.hexdigest()
            digests = [None] * 4
            dist.all_gather_object(digests, latents_sha256)
            if len(set(digests)) != 1:
                raise RuntimeError(f"Divergent final latents across ranks: {digests}")
        finally:
            profile.close()
            net._magcache = None
            net._sparse_plan = None
            cache.free()

        selection = plan.measured_selection
        layout = dict(
            valid=plan.valid,
            identity_blocks=plan.identity_blocks,
            max_mandatory=plan.max_mandatory,
            required=plan.required,
            k_sel=plan.k_sel,
        )
        video_r0 = video_cpu if rank == 0 else None
        audio_r0 = audio_cpu if rank == 0 else None
        del video, audio, video_cpu, audio_cpu, first, seq
        plan = cache = None
        _clean(torch, dist)
        trace.end()
        trace.idle()
        _check_swap("stage_b")
        hot_after_b = trace.job["hot_idle"]["allocated"]

        if _fingerprint(net) != fp_load:
            raise RuntimeError("Resident DiT parameter pointers changed during Stage B")

        timings_payload = {
            "denoise_s": denoise_s,
            "profile": args.profile,
            "layout": layout,
            "selection_audit": selection,
            "finite": finite_ok,
            "probe_start": args.probe_start,
            "total_model_evaluations": stop,
            "measured_indices": [x["step"] for x in step_records if x["measured"]],
            "measured_forward_s": sum(x["elapsed_s"] for x in step_records if x["measured"]),
            **components,
            "latents_sha256": latents_sha256,
            "first_frame_exact": first_exact,
            "steps": step_records,
            "sparse": asdict(policy),
            "cache": asdict(cache_cfg),
            "request": cond["request"],
        }
        _save_json(out_dir / f"timings-rank{rank}.json", timings_payload)

        # 4. Same-process Stage C: 4-node SP-4 Wan2.2 VAE FP32 strip decode + rank-0 EAR-VAE audio
        c_stats = None
        if args.limit == 16 or args.decode_probe:
            trace.begin("stage_c")
            t_lat = int(video_r0.shape[1]) if rank == 0 else 0
            meta = [t_lat]
            dist.broadcast_object_list(meta, src=0)
            native_frames = 1 + 4 * (meta[0] - 1)
            tail_dup = _compute_tail_dup(
                geom_args.fps, native_frames, geom_args.seconds, args.trim_tail_dup, pipe
            )
            frames, c_stats = decode_video_sp4(
                video_r0, rank, device, root / "vae/Wan2.2_VAE.pth", tail_dup=tail_dup
            )
            # Rank-zero postprocessing can fail after a successful collective decode.
            # Publish failure before peers enter their next clean-up barrier.
            decode_error = None
            try:
                if rank == 0:
                    if args.replace_frame0 and spec["image"]:
                        w, h_px = pipe.SIZES[geom_args.resolution][geom_args.aspect]
                        src_img = pipe.load_image(spec["image"])
                        anchor = np.asarray(
                            pipe.resizecrop(src_img, h_px, w).resize((w, h_px), Image.Resampling.LANCZOS)
                        )
                        if anchor.shape != frames[0].shape:
                            raise ValueError(
                                f"Frame-0 anchor shape mismatch: {anchor.shape} vs {frames[0].shape}"
                            )
                        c_stats["vae_frame0_mae"] = float(
                            np.abs(frames[0].astype(np.int16) - anchor.astype(np.int16)).mean()
                        )
                        frames[0] = anchor
                        c_stats["rgb_anchor_sha256"] = hashlib.sha256(anchor.tobytes()).hexdigest()
                        c_stats["frame0_replaced"] = True
                    t_aud = time.perf_counter()
                    decoder = SimpleNamespace(
                        device=device,
                        audio_vae=pipe.AudioVAE(
                            root / "ear_vae", root / "base/audio_latent_stats.safetensors", device
                        ),
                    )
                    audio_pcm = pipe.Magi2Pipeline._decode_audio(decoder, audio_r0)
                    del decoder
                    if not np.isfinite(audio_pcm).all():
                        raise ValueError("Nonfinite decoded audio")
                    if audio_pcm.ndim != 2 or audio_pcm.shape[1] != 2:
                        raise ValueError(f"Expected stereo [S, 2] PCM, got {audio_pcm.shape}")
                    samples = round(len(frames) * 44100 / geom_args.fps)
                    audio_out = np.pad(
                        audio_pcm[:samples],
                        ((0, max(0, samples - len(audio_pcm))), (0, 0)),
                    )
                    c_stats["audio_s"] = round(time.perf_counter() - t_aud, 3)
                    c_stats["audio_samples_in"] = int(len(audio_pcm))
                    c_stats["samples"] = int(samples)
                    if args.limit < 16:
                        c_stats["probe_only"] = True
                    else:
                        out_mp4 = out_dir / "output.mp4"
                        mux(frames, audio_out, geom_args.fps, out_mp4, loudnorm=args.loudnorm)
                        c_stats["output_mp4"] = str(out_mp4)
                        c_stats["output_sha256"] = hashlib.sha256(out_mp4.read_bytes()).hexdigest()
                    _save_json(out_dir / "stage_c.json", c_stats)
                    del frames, audio_pcm, audio_out
            except Exception as exc:
                decode_error = exc
            try:
                _verify_all(torch, dist, decode_error is None, "Rank zero failed to finalize Stage C", device)
            except RuntimeError as exc:
                if decode_error is not None:
                    raise exc from decode_error
                raise
            _clean(torch, dist)
            trace.end()
            trace.idle()
            _check_swap("stage_c")
            growth = trace.job["hot_idle"]["allocated"] - hot_after_b
            _verify_all(torch, dist, growth == 0, "Resident allocation drift after decode", device)
            if _fingerprint(net) != fp_load:
                raise RuntimeError("Resident DiT parameter pointers changed during Stage C")

        return {"timings": timings_payload, "stage_c": c_stats}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    run_resident(parse_args(argv))


if __name__ == "__main__":
    main()
