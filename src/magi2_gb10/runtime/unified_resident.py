"""Single-process resident MAGI-2 runner for four NVIDIA GB10 nodes.

Runs Stage A (2-layer streaming BF16 Qwen3.5-27B TP-4 + encoder-only Wan2.2 VAE),
Stage B (4-node bit-exact dense weight sharding + protected SM121 INT8 / fused W4A16 MoE
+ multimodal-protected sparse Triton attention + Log-SNR secant MagCache), and Stage C
(4-node SP-4 mixed BF16-conv / FP32 Wan2.2 VAE strip decoding + rank-0 EAR-VAE stereo
audio mux) inside one persistent NCCL world with zero subprocess restarts, zero Stage B/C
weight reloads, lockstep UMA hygiene, and strict runtime acceptance checks.
"""

from __future__ import annotations

from magi2_gb10.runtime.startup import policy, read_policy, transport
import argparse
from contextlib import contextmanager
from collections import Counter
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace


from magi2_gb10.runtime.director import Cancelled
from magi2_gb10.runtime.job_spec import (
    MAX_INT8_MOE_TOKENS,
    PRESETS,
    PROFILES,
    SOLVERS,
    V12_PLUS,
    V13_PLUS,
    _validate_args,
    cleanup_reason,
    frame_count,
    lockstep_cleanup_reason,
    queue,
    resolve_schedule,
    validate_int8_moe_tokens,
)


def _flush_file(path: Path) -> dict:
    started = time.perf_counter()
    has_sync = hasattr(os, "fdatasync")
    has_advise = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
    with path.open("r+b", buffering=0) as fp:
        size = os.fstat(fp.fileno()).st_size
        if size <= 0:
            raise RuntimeError(f"Empty output artifact: {path}")
        if has_sync:
            os.fdatasync(fp.fileno())
        if has_advise:
            os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return dict(
        file=path.name,
        bytes=size,
        fdatasync=has_sync,
        fadvise_dontneed=has_advise,
        ms=1000.0 * (time.perf_counter() - started),
    )


def _verify_all(torch_mod, dist_mod, ok: bool, label: str, device) -> None:
    err = torch_mod.tensor(int(not ok), device=device, dtype=torch_mod.int32)
    dist_mod.all_reduce(err, op=dist_mod.ReduceOp.MAX)
    if err.item():
        raise RuntimeError(label)


@contextmanager
def checked_local(torch, dist, device, label):
    """Vote on noncollective decoder work before starting the next gather."""
    try:
        yield
    except Exception as exc:
        try:
            _verify_all(torch, dist, False, label, device)
        except RuntimeError as failed:
            raise failed from exc
        raise
    _verify_all(torch, dist, True, label, device)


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


def _compute_tail_dup(fps: float, native_frames: int, seconds: float, trim_tail_dup: bool, pipe_mod) -> int:
    if trim_tail_dup:
        return 0
    target = frame_count(seconds, fps)
    if native_frames >= target:
        return 0
    if hasattr(pipe_mod, "tail_frames"):
        return int(pipe_mod.tail_frames(fps))
    return 1 if fps == 25.0 else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The exact-steps list excludes dense Sage attention only, subject to tail-sage."""
    ap = argparse.ArgumentParser(
        allow_abbrev=False, description="Single-process resident MAGI-2 inference on 4xGB10"
    )
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config", help="Single JSON request")
    inputs.add_argument("--jobs", help="JSON queue of requests or configuration filenames")
    ap.add_argument("--no-image", action="store_true", help="Ignore the first frame in the request")
    ap.add_argument("--geometry", type=int, nargs=3, metavar=("W", "H", "F"))
    for k in ("width", "height", "frames"):
        ap.add_argument("--" + k, type=int)
    ap.add_argument("--steps", type=int, help="Number of full solver intervals (default 16)")
    ap.add_argument(
        "--step-schedule", type=float, nargs="+", help="Descending unshifted times including 1 and 0"
    )
    ap.add_argument("--tail-sage", type=int, choices=(0, 36))
    ap.add_argument("--router", choices=("base", "ieee"))
    ap.add_argument("--router-tile", type=int, choices=(1, 2, 4, 8, 16, 32), default=8)
    ap.add_argument(
        "--save-artifacts",
        action="store_true",
        help="Save conditioning, latents and uncompressed RGB and PCM on rank zero",
    )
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
    ap.add_argument("--profile", choices=PROFILES, default="v1.4")
    ap.add_argument(
        "--preset",
        choices=PRESETS,
        default=None,
        help="v1.4+ schedule preset (quality=Euler-16 default, draft=UniPC2-10 preview, custom=expert overrides)",
    )
    ap.add_argument(
        "--solver",
        choices=SOLVERS,
        default=None,
        help="Flow integrator (euler or unipc2; requires --preset custom on v1.4+)",
    )
    ap.add_argument(
        "--allow-uncalibrated",
        action="store_true",
        default=False,
        help="Permit uncalibrated step counts or schedules under --preset custom",
    )
    ap.add_argument(
        "--moe-precision",
        choices=("int8", "w4a16"),
        default=None,
        help="Interior-step routed MoE precision (v1.3+ default: int8, <=200,000 padded tokens for both quality & draft; <=v1.2 default: w4a16)",
    )
    ap.add_argument(
        "--vae-dtype",
        choices=("bf16_conv", "fp32"),
        default=None,
        help="SP-4 Wan2.2 VAE decoder mode (v1.3+ default: bf16_conv; <=v1.2 default: fp32)",
    )
    ap.add_argument("--attn-backend", choices=("sage", "bf16"), default=None)
    ap.add_argument("--sparse-backend", choices=("a", "c1", "bf16"), default=None)
    keep = ap.add_mutually_exclusive_group()
    keep.add_argument(
        "--keep-frac",
        type=float,
        default=0.30,
        help="Requested fraction, raised when mandatory coverage needs more blocks",
    )
    keep.add_argument("--no-sparse", action="store_true", help="Force dense BF16 on every attention layer")
    ap.add_argument("--cond-cache-dir", help="Private Stage-A disk cache on rank zero (default off)")
    ap.add_argument("--cond-cache-entries", type=int, default=4)
    ap.add_argument("--cond-cache-mib", type=int, default=256)
    ap.add_argument("--preview-vae", help="Local Turbo VAE for reduced composition previews on rank zero")
    ap.add_argument("--preview-steps", type=int, nargs="+", help="Zero-based observation steps (default 1 and 2)")
    ap.add_argument("--preview-jobs", nargs="+", help="Restrict previews to these queue job names")
    ap.add_argument("--cancel-file", help="Any rank can request a manual queue stop with a regular file")
    ap.add_argument("--weight-manifest")
    ap.add_argument("--weight-sha256")
    ap.add_argument("--expected-latents", help="Pinned regression table keyed by queue job ID")
    ap.add_argument("--exact-steps", type=int, nargs="+", default=None,
                    help="Exclude dense Sage only. Does not disable sparse attention, tail-sage or MagCache.")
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
    ap.add_argument("--dense-steps", "--dense", dest="dense_steps", type=int, nargs="+", default=None)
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
    ap.add_argument("--limit", type=int, help="Execute a prefix or measured probe window")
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
    if min(args.cond_cache_entries, args.cond_cache_mib) <= 0:
        ap.error("Stage-A cache limits must be positive")
    if args.image and args.no_image:
        ap.error("Choose one of --image and --no-image")
    args = resolve_schedule(args)
    if (args.preview_steps or args.preview_jobs) and not args.preview_vae:
        ap.error("Preview options require --preview-vae")
    if args.preview_jobs and not args.jobs:
        ap.error("--preview-jobs requires --jobs")
    if args.preview_vae:
        if args.preview_steps is None:
            args.preview_steps = [s for s in (1, 2) if s < args.limit + args.probe_start] or [0]
        if (len(set(args.preview_steps)) != len(args.preview_steps) or
                any(i < 0 or i >= args.limit + args.probe_start for i in args.preview_steps)):
            ap.error("Preview indices must be unique and within the run")
    return args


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
    from magi2_gb10.runtime.telemetry import Trace, snap
    from magi2_gb10.runtime.process_info import bound_nccl, prepare, usage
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
        "snap": snap,
        "prepare": prepare,
        "usage": usage,
        "bound_nccl": bound_nccl,
        "parallel": parallel,
        "pipe": pipe,
    }


def _summary(args, name, spec, output, *, media_sha=None):
    from magi2_gb10.runtime.provenance import media_identity

    if media_sha is None:
        media_sha = media_identity(spec, dry=args.dry_run)
    cfg_payload = dict(
        profile=args.profile,
        preset=args.preset,
        solver=args.solver,
        steps=args.steps,
        step_schedule=args.step_schedule,
        dense_steps=args.dense_steps,
        exact_steps=args.exact_steps,
        cache_steps=args.cache_steps,
        local_q_bf16=args.local_q_bf16,
        peer_qk=args.peer_qk,
        moe_precision=args.moe_precision,
        vae_dtype=args.vae_dtype,
        keep_frac=args.keep_frac,
        attn_backend=args.attn_backend,
        sparse_backend=args.sparse_backend,
        tail_sage=args.tail_sage,
        router=args.router,
        router_tile=args.router_tile,
    )
    config_sha256 = hashlib.sha256(json.dumps(cfg_payload, sort_keys=True).encode()).hexdigest()
    def digest(fields):
        return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()

    delivery = {k: getattr(args, k) for k in ("loudnorm", "replace_frame0", "save_artifacts",
                                              "trim_tail_dup", "vae_dtype")}
    execution = {k: v for k, v in vars(args).items() if k not in
                 ("run_dir", "config", "jobs", "image", "dry_run", "weight_manifest")}
    execution["launch_policy"] = policy()._asdict()
    generation = {k: v for k, v in spec.items() if k not in ("config", "image", "reference_groups")}
    generation["media_sha256"] = media_sha
    generation.update({k: v for k, v in cfg_payload.items() if k != "vae_dtype"})
    for key in ("cache_thresh", "protect_id_refs", "protect_all_refs", "weight_sha256"):
        generation[key] = getattr(args, key)
    return dict(
        media_sha256=media_sha,
        generation_sha256=digest(generation),
        execution_policy_sha256=digest(execution),
        delivery_sha256=digest(dict(delivery, fps=spec["fps"], frames=spec["frames"], seconds=spec["seconds"])),
        mode="unified_resident",
        id=name,
        profile=args.profile,
        preset=args.preset,
        solver=args.solver,
        comparable_group=args.comparable_group,
        config_sha256=config_sha256,
        config=spec["config"],
        image=spec["image"],
        run_dir=str(output),
        reference_count=len(spec["reference_groups"]),
        enhance_prompt=False,
        effective_protection=bool(args.protect_id_refs and spec["reference_groups"]),
        resolution=spec["resolution"],
        aspect=spec["aspect_ratio"],
        width=spec["width"],
        height=spec["height"],
        frames=spec["frames"],
        seconds=spec["seconds"],
        fps=spec["fps"],
        seed=spec["seed"],
        steps=args.steps,
        step_schedule=args.step_schedule,
        max_padded_tokens=MAX_INT8_MOE_TOKENS if args.moe_precision == "int8" else 262144,
        measured_indices=list(range(args.probe_start, args.probe_start + args.limit)),
        **{
            k: getattr(args, k)
            for k in (
                "shard_dense",
                "split_dtype",
                "local_q_bf16",
                "peer_qk",
                "moe_precision",
                "vae_dtype",
                "keep_frac",
                "attn_backend",
                "sparse_backend",
                "router",
                "router_tile",
                "tail_sage",
                "dense_steps",
                "exact_steps",
                "cache_steps",
                "cache_thresh",
                "protect_id_refs",
                "protect_all_refs",
                "limit",
                "probe_start",
                "audit_selection",
                "decode_probe",
                "trim_tail_dup",
                "replace_frame0",
                "save_artifacts",
            )
        },
    )


def _digest(torch, tensor):
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def host_growth(snap, initial):
    pinned = snap["pinned_bytes"] - initial[0]
    rss = (snap["process_VmRSS"] - initial[1]) * 1024
    # Include lazy CPU libraries, tokenizer and allocator arenas in the cold-to-warm allowance.
    if pinned > 0 or rss > 5 * 2**30:
        raise ValueError(f"Host memory grew beyond budget: pinned={pinned}, RSS={rss}")
    return dict(pinned_growth_bytes=pinned, rss_growth_bytes=rss)


class ResidentRun:
    """One process group and model. Per-request tensors stay in nested call frames."""

    def __init__(self, args, deps, root):
        self.args = args
        self.d = SimpleNamespace(**deps)
        self.root = root
        self.torch = self.d.torch
        self.dist = self.d.dist
        self.device = self.d.parallel.init_distributed()
        self.rank = self.d.parallel.rank()
        self.weights = None
        self.load_count = 0
        self.checkpoints = []
        self.events = []
        self.guard = []
        self.writes = []
        self.active_output = None
        self._phase_files: dict[str, list[Path]] = {}

    def verify(self, ok, message):
        _verify_all(self.torch, self.dist, ok, message, self.device)

    def consensus(self, value, message):
        peers = [None] * 4
        self.dist.all_gather_object(peers, value)
        if len(set(peers)) != 1:
            raise RuntimeError(message)

    def local(self, fn, label):
        """Vote after rank-local work only. Do not wrap an unmatched collective."""
        error = None
        value = None
        try:
            value = fn()
        except Exception as exc:
            error = exc
        try:
            self.verify(error is None, label)
        except RuntimeError as failed:
            if error is not None:
                raise failed from error
            raise
        return value

    def save(self, path, data):
        self.local(lambda: _save_json(path, data), "Receipt write failed: " + path.name)

    def primary(self, fn, label):
        """Propagate failures from non-collective rank-zero work before the next collective."""
        return self.local(lambda: fn() if self.rank == 0 else None, label)

    def check_queue(self, jobs):
        opts = {k: v for k, v in vars(self.args).items() if k not in ("jobs", "config", "run_dir", "image", "weight_manifest")}
        # Paths may be local to rank zero. Other ranks only need the same
        # work order, sampling inputs, and media *layout*.
        shape = []
        for name, req in jobs:
            fields = {k: v for k, v in req.items() if k not in ("config", "image", "reference_groups")}
            shape.append((name, fields, bool(req["image"]), [sorted(g) for g in req["reference_groups"]]))
        signature = hashlib.sha256(json.dumps([opts, shape, policy()], sort_keys=True).encode()).hexdigest()
        self.consensus(signature, "Request or execution policy differs across ranks")

        self.expected = None
        if self.args.expected_latents:
            def expected():
                table = json.loads(Path(self.args.expected_latents).read_bytes())
                if any(name not in table for name, _ in jobs):
                    raise ValueError("Missing job in expected latents")
                return table
            self.expected = self.local(expected, "Invalid expected latent hashes")
            self.consensus(json.dumps(self.expected, sort_keys=True), "Regression controls differ")

        # Rank zero alone reads media. Resolve the manifest before the model load.
        def prepare():
            prepared = []
            for name, spec in jobs:
                for path in [spec["image"], *(p for ref in spec["reference_groups"] for p in ref.values())]:
                    if path and not Path(path).is_file():
                        raise FileNotFoundError(path)
                groups = self.d.pipe.parse_groups(json.dumps(spec["reference_groups"]))
                prepared.append(
                    self.d.pipe.Request(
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
                )
            return prepared

        requests = self.primary(prepare, "Invalid rank-zero media")
        def open_run():
            self.root.mkdir(exist_ok=True, parents=True)
            import socket
            current_log = os.getenv("NCCL_DEBUG_FILE", "").replace("%p", str(os.getpid())).replace(
                "%h", socket.gethostname().split(".")[0]
            )
            allowed = Path(current_log).resolve() if current_log else None
            for p in self.root.iterdir():
                if allowed is not None and p.resolve() == allowed:
                    continue
                if p.is_file() and p.name.startswith("nccl-") and p.name.endswith(".log"):
                    continue
                raise RuntimeError("Refusing to reuse a non-empty run directory")
        self.local(open_run, "Refusing to reuse a non-empty run directory")
        return requests

    def _collect(self):
        self.torch.cuda.synchronize()
        gc.collect()
        accel = getattr(self.torch, "accelerator", None)
        if accel is not None and hasattr(accel, "empty_host_cache"):
            accel.empty_host_cache()
        self.dist.barrier()
        self.torch.cuda.synchronize()

    def _release(self, point, reason, available):
        start = time.perf_counter()
        before = self.torch.cuda.memory_reserved()
        self.torch.cuda.empty_cache()
        self.events.append(
            dict(
                point=point,
                reason=reason,
                available_kib=available,
                bytes_before=before,
                bytes_after=self.torch.cuda.memory_reserved(),
                wall_s=time.perf_counter() - start,
            )
        )

    def _memfree_kib(self, fallback_kib: int) -> int:
        probe = getattr(self.d, "memfree", None)
        if callable(probe):
            return int(probe())
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="ascii").splitlines():
                if line.startswith("MemFree:"):
                    return int(line.split()[1])
        return int(fallback_kib)

    def flush_artifacts(self, phase: str) -> None:
        if self.rank != 0 or self.active_output is None:
            return
        for path in self._phase_files.pop(phase, ()):
            if path.is_file():
                self.writes.append(dict(phase=phase, **_flush_file(path)))
        _save_json(self.active_output / "artifact_hygiene.json", self.writes)

    def lockstep_reason(self, step: int, steps: int, available: int):
        if self.args.profile not in V13_PLUS:
            return cleanup_reason(step, steps, available)
        t = self.torch
        free = self._memfree_kib(available)
        slack = int(t.cuda.memory_reserved() - t.cuda.memory_allocated())
        ranks = [None] * 4
        self.dist.all_gather_object(ranks, (free, slack, available))
        minfree = min(x[0] for x in ranks)
        minavail = min(x[2] for x in ranks)
        peak_slack = max(x[1] for x in ranks)
        memory = [(f, s) for f, s, _ in ranks]
        reason = lockstep_cleanup_reason(step, steps, minavail, memory)
        self.guard.append(
            dict(
                step=step,
                local_free_kib=free,
                local_available_kib=available,
                local_slack_bytes=slack,
                min_free_kib=minfree,
                min_available_kib=minavail,
                max_slack_bytes=peak_slack,
                trigger=reason == "global_low_memfree",
                reason=reason,
            )
        )
        return reason

    def _phase(self, name, work):
        self.dist.barrier()
        trace = self.trace
        self.local(lambda: trace.begin(name), "Trace start failed")
        try:
            value = work()
            if self.args.profile in V13_PLUS and name in ("stage_a", "stage_b", "stage_c"):
                self.primary(lambda: self.flush_artifacts(name), "Artifact fdatasync / fadvise failed")
            self.torch.cuda.synchronize()
            self.dist.barrier()
        except Exception as first:
            def close_trace():
                trace.end()
                trace.data["cancelled_phase" if isinstance(first, Cancelled) else "failed_phase"] = trace.job
                trace.flush()

            if isinstance(first, Cancelled):
                # Only a synchronized cancellation may vote here. A cleanup failure
                # must reach every worker before generate() can accept a stop.
                self.local(close_trace, "Cancellation cleanup failed")
            else:
                try:
                    close_trace()
                except Exception as secondary:
                    first.add_note(f"Trace cleanup failed: {secondary!r}")
            raise
        self.local(trace.end, "Trace end failed")
        self._collect()
        if self.args.profile in V13_PLUS and name in ("stage_a", "stage_b", "stage_c"):
            self.dist.barrier()
            self._release("post_" + name, "phase", self.d.usage()[0])
            self.dist.barrier()
        elif name == "stage_c":
            self._release("post_stage_c", "phase", self.d.usage()[0])
            self.dist.barrier()
        self.local(trace.idle, "Trace idle failed")
        if not self.args.allow_swap:
            self.verify(trace.job["hot_idle"]["pswpout"] == self.start_pages, "Host swap-out in " + name)
        if self.weights is not None:
            self.verify(self.fingerprint() == self.weights, "Resident model changed in " + name)
        return value

    def fingerprint(self):
        model = self.net
        book = getattr(model, "_shard_book", None)
        scratch = getattr(book, "scratch", None)
        owned = _fingerprint(model)
        return owned if scratch is None else (*owned, (scratch.data_ptr(), scratch.nbytes))

    def checkpoint(self, label):
        snap = self.d.snap()
        if not self.checkpoints:
            self.host_baseline = (snap["pinned_bytes"], snap["process_VmRSS"])
        host = self.local(lambda: host_growth(snap, self.host_baseline), "Host memory budget exceeded")
        current = self.fingerprint()
        growth = snap["allocated"] - self.anchor
        ok = self.weights == current and self.load_count == 1
        record = dict(
            label=label,
            pid=os.getpid(),
            rank=self.rank,
            load_count=self.load_count,
            weight_storage_count=len(current),
            weights_unchanged=ok,
            pointer_sha256=hashlib.sha256(repr(current).encode()).hexdigest(),
            allocated_post_load=self.anchor,
            resident_growth_bytes=growth,
            **host,
            **snap,
        )
        self.checkpoints.append(record)
        self.save(self.root / f"residency-rank{self.rank}.json", self.checkpoints)
        self.verify(ok and growth == 0, "Resident tensors changed after " + label)
        if not self.args.allow_swap:
            self.verify(snap["pswpout"] == self.start_pages, "Host swap-out after " + label)
        print("RESIDENT", label, self.rank, growth, flush=True)

    def load(self):
        d = self.d
        args = self.args
        self.trace = self.local(lambda: d.Trace(self.rank, path=self.root / f"load-rank{self.rank}.json"), "Trace setup failed")
        self.start_pages = self.trace.data["initial"]["pswpout"]
        self.trace.data["versions"] = d.versions
        self.trace.data["allocator"] = os.environ.get("PYTORCH_ALLOC_CONF")
        self.trace.data["cache_paths"] = {
            k: os.environ.get(k)
            for k in ("TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR")
        }
        self.trace.data["package"] = str(Path(__file__).resolve())
        self.trace.data["workspace"] = d.prepare(self.torch, d.sm, args.profile in V12_PLUS)
        self._collect()
        from magi2_gb10.runtime.provenance import load_inventory
        self.manifest, self.inventory = self.local(
            lambda: load_inventory(d.MODEL, self.rank, args.weight_manifest, args.weight_sha256),
            "Weight manifest verification failed",
        )
        self.consensus(self.manifest, "Weight manifests disagree")
        self.trace.data["weight_manifest_sha256"] = self.manifest
        pack = d.MODEL / f"ep4_ready/rank{self.rank}"
        self.ec = d.sm.load_config(str(pack / "base/config.json")).evaluation_config

        def construct():
            self.load_count += 1
            d.stream_load.advise_magi(d.MODEL)
            net = d.sm.load(
                pack,
                self.rank,
                args.split_dtype,
                "w4a16",
                False,
                self.device,
                dense_mxfp8=False,
                local_router=True,
                fused=True,
                indirect=True,
                shard_dense=args.shard_dense,
                inventory=self.inventory, manifest_sha256=self.manifest,
            )
            net.fast_norm = args.profile != "v1.0"
            net.local_q_bf16 = args.local_q_bf16
            net.peer_qk = args.peer_qk
            for module in net.modules():
                if isinstance(module, d.sm.EP):
                    module.legacy = not net.fast_norm
                    module.router_kind = args.router
                    module.router_tile = args.router_tile
                    module.moe_precision = args.moe_precision
                    module.total_steps = args.steps
                if isinstance(module, d.sm.MX):
                    module.single_out = args.profile in V12_PLUS
            net.forward = d.sm.p0.transformer_forward.__get__(net)
            return net

        self.net = self._phase("load", construct)
        self.weights = self.fingerprint()
        self.anchor = self.trace.job["hot_idle"]["allocated"]
        self.trace.data["io"] = d.stream_load.streamed
        self.trace.data["weight_and_scratch_bytes"] = sum(s for _, s in self.weights)
        self.local(self.trace.flush, "Trace write failed")
        self.checkpoint("post_load")

    def _resolved_geometry(self, spec):
        pipe = self.d.pipe
        wh = ((spec["width"], spec["height"]) if spec["width"]
              else pipe.SIZES[spec["resolution"]][spec["aspect_ratio"]])
        frames = spec["frames"]
        if frames is None:
            stride = self.ec.vae_stride[0]
            n, _ = pipe.latent_lengths(spec["seconds"], spec["fps"], stride)
            native = 1 + stride * (n - 1)
            frames = native + _compute_tail_dup(
                spec["fps"], native, spec["seconds"], self.args.trim_tail_dup, pipe
            )
        return *wh, frames, spec["fps"], spec["seconds"]

    def encode(self, req, spec, out):
        from contextlib import ExitStack
        from copy import copy
        from magi2_gb10.runtime import cond_cache as cc
        args, d = self.args, self.d
        enabled = bool(args.cond_cache_dir and self.manifest and cc.supported(spec))
        if enabled:
            from magi2_gb10.runtime.streaming_qwen_tp4 import TARGET_LAST_LAYER

            local = self.local(lambda: cc.environment_id(d, self.rank), "Encoder fingerprint failed")
            environments = [None] * 4
            self.dist.all_gather_object(environments, local)
        with ExitStack() as snapshots:
            def prepare():
                if not cc.supported(spec) or not (spec["image"] or spec["reference_groups"]):
                    return req, spec
                fixed = snapshots.enter_context(cc.snapshot(spec))
                frozen = copy(req)
                frozen.image = fixed["image"]
                frozen.reference_groups = d.pipe.parse_groups(json.dumps(fixed["reference_groups"]))
                return frozen, fixed

            frozen = self.primary(prepare, "Cannot snapshot input images")
            source, fixed = frozen if self.rank == 0 else (None, spec)
            if not enabled:
                return self._encode(req, source, fixed, out, "bypass" if args.cond_cache_dir else "off")

            def lookup():
                store = cc.Store(args.cond_cache_dir, entries=args.cond_cache_entries,
                                 max_bytes=args.cond_cache_mib * 2**20)
                key = cc.key(fixed, geometry=self._resolved_geometry(fixed), layer=TARGET_LAST_LAYER,
                             manifest=self.manifest, environment=cc.digest(environments))
                blob = store.get(key)
                cached = cc.deserialize(self.torch, blob, req) if blob is not None else None
                return key, store, cached

            row = self.primary(lookup, "Condition cache read or validation failed")
            hit = [row is not None and row[2] is not None]
            self.dist.broadcast_object_list(hit, src=0)
            self.trace.data["conditioning_cache"] = "hit" if hit[0] else "miss"
            return self._encode(req, source, fixed, out, self.trace.data["conditioning_cache"], row)

    def _encode(self, req, source, spec, out, status, row=None):
        from magi2_gb10.runtime.cond_cache import serialize, supported
        from magi2_gb10.runtime.midclip_reroll import request_id
        from dataclasses import is_dataclass

        d = self.d
        if status == "hit":
            text, stats = None, {}
        else:
            text, stats = d.encode_text_streaming_tp4(
                d.pipe,
                source.prompt if source else "",
                source.reference_groups if source else [],
                self.rank,
                self.device,
                root=d.MODEL, inventory=self.inventory,
            )
            self.consensus(hashlib.sha256(_digest(self.torch, text)).hexdigest(), "Text mismatch across ranks")

        def media():
            from magi2_gb10.runtime.provenance import freeze_frame
            from copy import copy

            ts = time.perf_counter()
            size = {"size": (spec["width"], spec["height"])} if spec["width"] else {}
            self.anchor_rgb = None
            frozen = copy(source)
            pkg = row[2] if row else None
            if source.image:
                wh = size.get("size") or d.pipe.SIZES[spec["resolution"]][spec["aspect_ratio"]]

                def crop(path):
                    img = d.pipe.resizecrop(d.pipe.load_image(path), wh[1], wh[0])
                    return d.np.asarray(img.resize(wh, d.Image.Resampling.LANCZOS))

                with freeze_frame(source.image, crop) as (path, self.anchor_rgb, digest):
                    if pkg is None:
                        frozen.image = path
                        pkg = d.encode_media_encoder_only(d.pipe, frozen, text, self.device, root=d.MODEL, **size)
                    stats["source_sha256"] = digest
                    stats["rgb_anchor_sha256"] = hashlib.sha256(self.anchor_rgb.tobytes()).hexdigest()
            elif pkg is None:
                pkg = d.encode_media_encoder_only(d.pipe, source, text, self.device, root=d.MODEL, **size)
            if source is not req or row:
                pkg["request"] = asdict(req) if is_dataclass(req) else vars(req).copy()
            if (pkg["first_frame"] is None) != (req.image is None):
                raise RuntimeError("Unexpected first-frame conditioning")
            stats.update(
                conditioning_cache=status, media_s=time.perf_counter() - ts,
                text_sha256=hashlib.sha256(_digest(self.torch, pkg["text"] if text is None else text)).hexdigest(),
                prompt_sha256=hashlib.sha256(req.prompt.encode()).hexdigest(),
                references=len(req.reference_groups),
                anchored=req.image is not None,
            )
            if supported(spec):
                stats["reroll_request_sha256"] = request_id(spec)
            if row:
                stats["cache_key"] = row[0]
                if status == "miss":
                    stats["cache_write"] = row[1].put(row[0], serialize(self.torch, pkg))
            from magi2_gb10.runtime.provenance import media_identity

            self._encoded_media = media_identity(spec)
            stats["media_sha256"] = self._encoded_media
            _save_json(out / "stage_a.json", stats)
            if self.args.save_artifacts:
                cond_path = out / "cond_opt.pt"
                self.torch.save(pkg, cond_path)
                self._phase_files.setdefault("stage_a", []).append(cond_path)
            return pkg

        cond = self.primary(media, "Condition encoding failed")
        return d.parallel.broadcast_object(cond)

    def _gather_control(self, value):
        peers = [None] * 4
        self.dist.all_gather_object(peers, value)
        return peers

    def _cancel_boundary(self, completed):
        from magi2_gb10.runtime.director import Cancelled, cancelled

        if cancelled(self.args.cancel_file, self._gather_control):
            raise Cancelled(completed)

    def _director(self, seq, out):
        from magi2_gb10.runtime.director import PreviewSequence, headroom, render

        args = self.args
        if not args.preview_vae or (args.preview_jobs and out.name not in args.preview_jobs):
            return seq
        previews = self.trace.data["previews"] = []

        def selected(i):
            if i not in args.preview_steps:
                return False
            free, available = self.local(lambda: (self._memfree_kib(0), self.d.usage()[0]),
                                         "Preview memory probe failed")
            peers = self._gather_control((free, available))
            allowed = headroom(free, available, self._gather_control)
            previews.append(dict(step=i, min_free_kib=min(x[0] for x in peers),
                                 min_available_kib=min(x[1] for x in peers),
                                 state="allowed" if allowed else "skipped_headroom"))
            return allowed

        def observe(i, video, ts, velocity):
            return render(args.preview_vae, i, video, ts, velocity, out)

        def execute(fn):
            # The diagnostic is never in the solver's feedback path. Local failures
            # are recorded without introducing a decision about a shot's quality.
            def attempt():
                try:
                    return fn()
                except (OSError, ImportError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                    return dict(state="skipped_error", error=type(exc).__name__)

            try:
                result = self.primary(attempt, "Preview failed")
            finally:
                self._collect()
                self.local(lambda: self._release("preview", "director", self.d.usage()[0]),
                           "Preview cache release failed")
                self.dist.barrier()
            update = [result]
            self.dist.broadcast_object_list(update, src=0)
            previews[-1].update(update[0])
            self.primary(lambda: _save_json(out / "previews.json", previews), "Preview receipt failed")

        return PreviewSequence(seq, selected, observe, execute)

    def _cancelled(self, name, out, completed):
        self.anchor_rgb = None
        self._collect()
        self.dist.barrier()
        self.local(lambda: self._release("cancelled", "manual", self.d.usage()[0]),
                   "Cancellation cache release failed")
        self.dist.barrier()
        self.checkpoint("cancelled")
        final = self.checkpoints[-1]
        summary = dict(cancelled=True, full_generation=False, rank=self.rank, name=name,
                       completed_steps=completed, load_count=self.load_count,
                       pswpout_delta=final["pswpout"] - self.start_pages,
                       resident_growth_bytes=final["resident_growth_bytes"],
                       **self.local(transport, "NCCL transport check failed"))
        self.trace.data.update(cancelled=True, final=final, cleanups=self.events)
        self.local(self.trace.flush, "Cancel trace write failed")
        self.save(out / f"cancelled-rank{self.rank}.json", summary)
        print("CANCELLED", name, completed, flush=True)
        return {"summary": summary}

    def denoise(self, cond, spec, out):
        args, d, t = self.args, self.d, self.torch
        stop = args.probe_start + args.limit
        enabled = args.keep_frac < 1.0
        policy = d.SparseConfig(
            enabled=enabled,
            keep_frac=args.keep_frac,
            dense_steps=tuple(args.dense_steps),
            protect_all_refs=args.protect_all_refs,
            protect_id_refs=args.protect_id_refs and bool(spec["reference_groups"]),
            backend=args.attn_backend,
            sparse_backend=args.sparse_backend,
            exact_steps=tuple(args.exact_steps),
            steps=args.steps,
            tail_sage=args.tail_sage,
        )
        skips = tuple(i for i in args.cache_steps if i + 1 < stop) if args.solver == "euler" else ()
        enable_cache = (args.solver == "euler") and (bool(skips) or args.limit < args.steps)
        cfg = d.MagCacheConfig(
            enabled=enable_cache,
            pressure_test=(args.solver == "euler") and (args.limit < args.steps),
            thresh=args.cache_thresh,
            max_skips=len(skips),
            steps=args.steps,
            protected_steps=tuple(i for i in range(args.steps) if i not in skips),
            allowed_steps=skips,
        )
        params = SimpleNamespace(
            resolution=spec["resolution"],
            aspect=spec["aspect_ratio"],
            fps=spec["fps"],
            seconds=spec["seconds"],
            seed=spec["seed"],
            frames=spec["frames"],
            size=(spec["width"], spec["height"]) if spec["width"] else None,
        )
        seq, video, audio = d.geometry(cond, self.ec, params, self.device)
        plan = d.SparsePlan.from_sequence(seq, policy)
        if plan.valid > 2**18 and args.profile in V12_PLUS:
            raise ValueError(
                f"{args.profile} attention supports at most 262144 valid tokens including references"
            )
        if args.moe_precision == "int8":
            self.consensus(int(seq.total), "Padded sequence length differs across ranks")
            validate_int8_moe_tokens(int(seq.total))
        plan.audit_selection = args.audit_selection and plan.cfg.enabled
        plan.padded_output = args.profile in V12_PLUS
        plan.fused_rotation = args.profile in V12_PLUS
        layout = dict(
            valid=plan.valid,
            total=seq.total,
            V=plan.V,
            A=plan.A,
            L=plan.L,
            grid=seq.grid,
            ref_spans=plan.ref_spans,
            ref_blocks=plan.ref_count,
            identity_blocks=plan.identity_blocks,
            max_mandatory=plan.max_mandatory,
            required=plan.required,
            k_sel=plan.k_sel,
            nbN=plan.nbN,
            requested_blocks=round(plan.nbN * args.keep_frac),
            clamped=plan.k_sel > round(plan.nbN * args.keep_frac),
            effective_fraction=plan.k_sel / plan.nbN,
            mask_sha256=hashlib.sha256(plan.mandatory_mask.cpu().numpy().tobytes()).hexdigest(),
        )
        print("LAYOUT", json.dumps(layout), flush=True)
        self.save(out / f"geometry-rank{self.rank}.json", layout)
        first = cond["first_frame"]
        if first is not None:
            first = first.to(self.device)
            if first.shape != video[:, :1].shape:
                raise ValueError("First-frame latent shape mismatch")
        cache = d.MagCacheState(cfg)
        net = self.net
        net.local_q_bf16 = args.local_q_bf16
        net.peer_qk = args.peer_qk
        experts = [m for m in net.modules() if isinstance(m, d.sm.EP)]
        if len(experts) != 36:
            raise RuntimeError("Expected 36 EP layers")
        for m in experts:
            m.total_steps = args.steps
            m.moe_precision = args.moe_precision
        profile = d.StepProfile(net, d.parallel, d.sm.mag)
        net._magcache = cache if cfg.enabled else None
        net._sparse_plan = plan
        records = []
        t.cuda.synchronize()
        self.dist.barrier()
        start = last = time.perf_counter()

        def evaluate(*a, **kw):
            nonlocal last
            i = len(records)
            self._cancel_boundary(i)
            available, pages = d.usage()
            reason = self.lockstep_reason(i, args.steps, available)
            if reason:
                if args.profile in V13_PLUS:
                    self.dist.barrier()
                self._release(i, reason, available)
                if args.profile in V13_PLUS:
                    self.dist.barrier()
            plan.step = cache.step = i
            plan.calls.clear()
            plan.bounded_calls.clear()
            plan.device_bounds.clear()
            for m in experts:
                m.step = i
            before = time.perf_counter()
            pred = net(*a, **kw)
            good = t.isfinite(pred).all()
            bounds = None
            if plan.device_bounds:
                bounds = t.stack(plan.device_bounds)
                good = good & (bounds <= 76).all()
            self.verify(
                bool(good.item()) and (args.allow_swap or pages == self.start_pages),
                "Invalid velocity, sparse bound or swap-out",
            )
            t.cuda.synchronize()
            now = time.perf_counter()
            marks = profile.report()
            skipped = bool(cache.history and cache.history[-1]["skipped"])
            book = getattr(net, "_shard_book", None)
            if book is not None:
                marks.update(book.timings(skipped))
                marks["activation_comm_ms"] = marks["comm_ms"]
                marks["comm_ms"] += marks["weight_gather_ms"]
            layers = [0, 39] if skipped else list(range(40))
            if marks["attention_calls"] != len(layers) or marks["flash_calls"] != len(layers):
                raise RuntimeError("Unexpected attention call count")
            sparse = plan.is_sparse_step()
            if plan.calls != [(layer, plan.cfg.route(i, layer, sparse)) for layer in layers]:
                raise RuntimeError("Unexpected attention dispatch")
            kinds = dict(Counter(kind for _, kind in plan.calls))
            if len(plan.bounded_calls) != kinds.get("sparse_c1", 0) or len(plan.device_bounds) != kinds.get(
                "sparse_a", 0
            ):
                raise RuntimeError("Missing sparse range checks")
            if bounds is not None:
                marks["bound_max"] = float(bounds.max())
                marks["bound_layers"] = len(plan.device_bounds)
            records.append(
                dict(
                    step=i,
                    solver=args.solver,
                    measured=i >= args.probe_start,
                    attention_kinds=kinds,
                    protected_layers=[layer for layer, kind in plan.calls if kind == "dense_bf16"],
                    bounded_calls=plan.bounded_calls.copy(),
                    elapsed_s=now - last,
                    forward_s=now - before,
                    timestamp_ns=time.time_ns(),
                    skipped=skipped,
                    sparse=bool(sparse),
                    selected_blocks=plan.k_sel if sparse else plan.nbN,
                    total_blocks=plan.nbN,
                    trim_reason=reason,
                    mem=d.snap(),
                    **marks,
                )
            )
            print(
                "STEP",
                i + 1,
                round(now - last, 3),
                "s",
                kinds,
                "skip",
                skipped,
                "cleanup",
                reason,
                flush=True,
            )
            self.save(out / f"steps-rank{self.rank}.json", records)
            last = time.perf_counter()
            return pred

        try:
            video, audio = d.flow.run(
                evaluate,
                self._director(seq, out),
                video=video,
                audio=audio,
                first_frame=first,
                steps=args.steps,
                video_shift=self.ec.shift,
                audio_shift=self.ec.audio_shift,
                cache=cache,
                limit=stop,
                schedule=args.step_schedule,
                solver=args.solver,
            )
            self._cancel_boundary(len(records))
            t.cuda.synchronize()
            elapsed = time.perf_counter() - start
            exact = None if first is None else bool(t.equal(video[:, :1], first.to(video)))
            finite = bool(t.isfinite(video).all() and t.isfinite(audio).all())
            self.verify(len(records) == stop and exact is not False and finite, "Invalid final latents")
        finally:
            profile.close()
            net._magcache = net._sparse_plan = None
            cache.free()
        lat = {"video": video.detach().cpu(), "audio": audio.detach().cpu(), "fps": params.fps}
        h = hashlib.sha256()
        components = {}
        for k in ("video", "audio"):
            raw = _digest(t, lat[k])
            h.update(raw)
            components[k + "_sha256"] = hashlib.sha256(raw).hexdigest()
        self.consensus(h.hexdigest(), "Latent mismatch across ranks")
        if self.expected is not None:
            expected = self.expected[out.name]
            self.verify(components == expected, f"Latent drift in {out.name}: {components} vs {expected}")
        timings = dict(
            denoise_s=elapsed,
            profile=args.profile,
            preset=args.preset,
            solver=args.solver,
            comparable_group=args.comparable_group,
            local_q_bf16=args.local_q_bf16,
            peer_qk=args.peer_qk,
            moe_precision=args.moe_precision,
            vae_dtype=args.vae_dtype,
            layout=layout,
            selection_audit=plan.measured_selection,
            finite=finite,
            first_frame_exact=exact,
            probe_start=args.probe_start,
            total_model_evaluations=stop,
            measured_indices=[r["step"] for r in records if r["measured"]],
            measured_forward_s=sum(r["forward_s"] for r in records if r["measured"]),
            steps=records,
            latents_sha256=h.hexdigest(),
            sparse=asdict(plan.cfg),
            cache=asdict(cfg),
            history=cache.history,
            uma_guards=self.guard,
            request=cond["request"],
            **components,
        )
        self.save(out / f"timings-rank{self.rank}.json", timings)
        if args.save_artifacts:
            lat_path = out / "latents_opt.pt"
            self.primary(lambda: t.save(lat, lat_path), "Failed saving latents")
            if self.rank == 0:
                self._phase_files.setdefault("stage_b", []).append(lat_path)
        return (lat if self.rank == 0 else None), timings

    def decode(self, lat, spec, out):
        d, args = self.d, self.args
        np = d.np
        length = [lat["video"].shape[1] if self.rank == 0 else 0]
        self.dist.broadcast_object_list(length, src=0)
        native = 1 + 4 * (length[0] - 1)
        target = spec["frames"]
        tail = (
            0
            if target
            else _compute_tail_dup(spec["fps"], native, spec["seconds"], args.trim_tail_dup, d.pipe)
        )
        frames, stats = d.decode_video_sp4(
            lat["video"] if self.rank == 0 else None,
            self.rank,
            self.device,
            d.MODEL / "vae/Wan2.2_VAE.pth",
            tail_dup=tail,
            mixed=(args.vae_dtype == "bf16_conv"),
        )

        def finalize():
            rgb = frames if not target else frames[:target]
            size = (
                (spec["width"], spec["height"])
                if spec["width"]
                else d.pipe.SIZES[spec["resolution"]][spec["aspect_ratio"]]
            )
            width, height = size
            if rgb.shape != (target or native + tail, height, width, 3):
                raise ValueError("Decoded frame geometry differs from request")
            stats["frame0_replaced"] = False
            if args.replace_frame0 and spec["image"]:
                anchor = self.anchor_rgb
                if anchor.shape != rgb[0].shape:
                    raise ValueError("Anchor geometry mismatch")
                stats["vae_frame0_mae"] = float(
                    np.abs(rgb[0].astype(np.int16) - anchor.astype(np.int16)).mean()
                )
                rgb[0] = anchor
                if not np.array_equal(rgb[0], anchor):
                    raise ValueError("Failed to restore anchor")
                stats.update(
                    rgb_anchor_sha256=hashlib.sha256(anchor.tobytes()).hexdigest(), frame0_replaced=True
                )
            clock = time.perf_counter()
            decoder = SimpleNamespace(
                device=self.device,
                audio_vae=d.pipe.AudioVAE(
                    d.MODEL / "ear_vae", d.MODEL / "base/audio_latent_stats.safetensors", self.device
                ),
            )
            raw = d.pipe.Magi2Pipeline._decode_audio(decoder, lat["audio"])
            del decoder
            d.stream_load.advise_magi(d.MODEL)
            if raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all():
                raise ValueError("Invalid stereo audio")
            count = round(len(rgb) * 44100 / spec["fps"])
            pcm = raw[:count]
            if len(pcm) < count:
                pcm = np.pad(pcm, ((0, count - len(pcm)), (0, 0)))
            stats.update(
                audio_s=time.perf_counter() - clock, frames=len(rgb), samples=count, audio_samples_in=len(raw)
            )
            if args.limit < args.steps:
                stats["probe_only"] = True
            else:
                path = out / ".staged.mp4"
                if args.save_artifacts:
                    rgb_path = out / "output.rgb.npy"
                    pcm_path = out / "output.pcm.npy"
                    np.save(rgb_path, rgb)
                    np.save(pcm_path, raw)
                    np.save(out / "output.aligned.npy", pcm)
                    self._phase_files.setdefault("stage_c", []).extend([rgb_path, pcm_path, out / "output.aligned.npy"])
                clock = time.perf_counter()
                try:
                    stats["audio"] = d.mux(rgb, pcm, spec["fps"], path, loudnorm=args.loudnorm)
                except Exception:
                    if not args.save_artifacts:
                        lat_path = out / "latents_opt.pt"
                        if not lat_path.exists():
                            d.torch.save(lat, lat_path)
                        np.save(out / "output.rgb.npy", rgb)
                        np.save(out / "output.pcm.npy", raw)
                        np.save(out / "output.aligned.npy", pcm)
                    raise
                if not stats["audio"] or stats["audio"]["samples"] != count:
                    raise ValueError("Missing AAC readback")
                self._phase_files.setdefault("stage_c", []).append(path)
                stats["mux_s"] = time.perf_counter() - clock
                stats["output_mp4"] = "output.mp4"
                with path.open("rb") as f:
                    stats["output_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            _save_json(out / "stage_c.json", stats)
            return stats

        return self.primary(finalize, "Rank zero failed to finalize Stage C")

    def generate(self, name, spec, request):
        out = self.root / name if self.args.jobs else self.root
        if self.args.jobs:
            self.local(out.mkdir, "Job directory creation failed")
        self.active_output = out
        self.events = []
        self.guard = []
        self.writes = []
        self._phase_files = {"stage_a": [], "stage_b": [], "stage_c": []}
        self.trace = self.local(lambda: self.d.Trace(self.rank, path=out / f"uma-rank{self.rank}.json"), "Trace setup failed")
        self.trace.data.update(case=name, policy=vars(self.args), versions=self.d.versions)
        print(
            "BEGIN_REQUEST",
            name,
            f"profile={self.args.profile}",
            f"preset={self.args.preset}",
            f"solver={self.args.solver}",
            f"steps={self.args.steps}",
            f"comparable_group={self.args.comparable_group}",
            flush=True,
        )
        try:
            self._cancel_boundary(0)
        except Cancelled:
            return self._cancelled(name, out, 0)
        if self.inventory is not None:
            from magi2_gb10.runtime.provenance import identity
            def unchanged():
                if any(identity(p.stat()) != old for p, old in self.inventory.items()):
                    raise ValueError("Weight files changed after verification")
            self.local(unchanged, "Weight identity changed")
        from magi2_gb10.runtime.provenance import media_identity

        media = [self.primary(lambda: media_identity(spec), "Cannot bind input media")]
        self.dist.broadcast_object_list(media, src=0)
        cond = self._phase("stage_a", lambda: self.encode(request, spec, out))
        self.verify(self.rank != 0 or self._encoded_media == media[0], "Media changed during encoding")
        stopped = None
        try:
            lat, timings = self._phase("stage_b", lambda cond=cond: self.denoise(cond, spec, out))
        except Cancelled as exc:
            stopped = exc.completed
        del cond
        if stopped is not None:
            return self._cancelled(name, out, stopped)
        stats = None
        if self.args.limit == self.args.steps or self.args.decode_probe:
            stats = self._phase("stage_c", lambda lat=lat: self.decode(lat, spec, out))
        del lat
        self._collect()
        self.checkpoint(name or "single")
        final = self.checkpoints[-1]
        self.trace.data.update(cleanups=self.events, final=final, load_count=self.load_count)
        self.local(self.trace.flush, "Trace write failed")
        warm = sum(z["wall_s"] for z in self.trace.data["jobs"])
        identity = _summary(self.args, name, spec, out, media_sha=media[0])
        summary = dict(
            weight_manifest_sha256=self.manifest,
            pinned_bytes=final["pinned_bytes"], pinned_growth_bytes=final["pinned_growth_bytes"],
            rss_growth_bytes=final["rss_growth_bytes"],
            **{k: v for k, v in identity.items() if k.endswith("_sha256")},
            name=name,
            rank=self.rank,
            pid=os.getpid(),
            profile=self.args.profile,
            preset=self.args.preset,
            solver=self.args.solver,
            comparable_group=self.args.comparable_group,
            steps=len(timings["steps"]),
            cache_steps=self.args.cache_steps,
            step_schedule=self.args.step_schedule,
            warm_s=warm,
            full_generation=self.args.limit == self.args.steps,
            finite=timings["finite"],
            pswpout_delta=final["pswpout"] - self.start_pages,
            resident_growth_bytes=final["resident_growth_bytes"],
            cleanups=self.events,
            **self.local(transport, "NCCL transport check failed"),
            **{k: timings[k] for k in ("latents_sha256", "video_sha256", "audio_sha256")},
        )
        self.save(out / f"result-rank{self.rank}.json", summary)
        if summary["full_generation"]:
            self.verify(self.args.allow_swap or final["pswpout"] == self.start_pages, "Refusing MP4 publication after swap")
            self.primary(lambda: (out / ".staged.mp4").replace(out / "output.mp4"), "MP4 publish failed")
        print(
            "END_REQUEST",
            name,
            "phases_s",
            round(warm, 3),
            "growth",
            summary["resident_growth_bytes"],
            flush=True,
        )
        return {"timings": timings, "stage_c": stats, "summary": summary}


def run_resident(args: argparse.Namespace, deps: dict | None = None) -> dict:
    args.launch_policy = policy()._asdict()
    jobs = queue(args)
    root = Path(args.run_dir).expanduser().resolve()
    for _, spec in jobs:
        _validate_args(args, spec)
    if args.preview_jobs and not set(args.preview_jobs) <= {name for name, _ in jobs}:
        raise ValueError("Unknown preview job")
    if args.dry_run:
        entries = [_summary(args, name, spec, root / name if args.jobs else root) for name, spec in jobs]
        result = {"mode": "unified_resident", "jobs": entries} if args.jobs else entries[0]
        print(json.dumps(result, indent=2))
        return result
    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        raise RuntimeError("unified_resident requires four workers")
    d = _load_runtime_deps() if deps is None else deps
    torch, dist = d["torch"], d["dist"]
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    d["cx7_ring"].install(d["parallel"])
    if not dist.is_initialized():
        from datetime import timedelta
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda:0"), timeout=timedelta(minutes=10))
    try:
        with torch.no_grad():
            session = ResidentRun(args, d, root)
            if deps is None:
                error = None
                try:
                    session.d.versions = d["bound_nccl"](torch)
                    if args.attn_backend == "sage":
                        from sageattention import sageattn_qk_int8_pv_fp8_cuda

                        if not callable(sageattn_qk_int8_pv_fp8_cuda):
                            raise ImportError("Missing SageAttention FP8 API")
                    print("RUNTIME", session.d.versions, flush=True)
                except Exception as exc:
                    error = exc
                    print("Library check failed:", exc, flush=True)
                session.verify(error is None, "Check NCCL and SageAttention installations on every node")
            requests = session.check_queue(jobs)
            session.load()
            results = []
            for index, (name, spec) in enumerate(jobs):
                result = session.generate(name, spec, requests[index] if requests is not None else None)
                if not args.jobs:
                    return result
                results.append(result["summary"])
                if result["summary"].get("cancelled"):
                    return {"cancelled": True, "jobs": results, "load_count": session.load_count}
                del result
            return {"jobs": results, "load_count": session.load_count}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    run_resident(parse_args(argv))


if __name__ == "__main__":
    main()
