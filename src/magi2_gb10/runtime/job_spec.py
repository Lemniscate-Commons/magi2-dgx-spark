# SPDX-License-Identifier: Apache-2.0
"""CPU-only request and schedule validation for the four-rank resident runner."""

import json
import math
import re
from pathlib import Path

PROFILES = ("v1.4", "v1.3", "v1.2", "v1.1", "v1.0")
PRESETS = ("quality", "draft", "custom")
SOLVERS = ("euler", "unipc2")
V14_PROFILES = ("v1.4",)
V13_PLUS = ("v1.4", "v1.3")
V12_PLUS = ("v1.4", "v1.3", "v1.2")
MAX_INT8_MOE_TOKENS = 200000
REPO = Path(__file__).resolve().parents[3]
MEDIA = {"image_path", "video_path", "audio_path"}


def validate_int8_moe_tokens(total_tokens: int) -> None:
    if isinstance(total_tokens, bool) or not isinstance(total_tokens, int) or total_tokens <= 0 or total_tokens > MAX_INT8_MOE_TOKENS:
        raise ValueError(
            f"Protected INT8 MoE supports at most {MAX_INT8_MOE_TOKENS} padded tokens (got {total_tokens}). "
            "Use --profile v1.2 or --moe-precision w4a16 for sequences above 200000 tokens."
        )


def _path(value, directory):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a non-empty media path")
    p = Path(value).expanduser()
    if p.is_absolute():
        return str(p.resolve())
    nearby = directory / p
    return str((nearby if nearby.exists() else REPO / p).resolve())


def _groups(groups, directory):
    if not isinstance(groups, list):
        raise ValueError("reference_groups must be an array")
    result = []
    for row in groups:
        if not isinstance(row, dict) or not row or not set(row) <= MEDIA:
            raise ValueError("Unknown reference group")
        if "image_path" in row and len(row) != 1:
            raise ValueError("Image references occupy separate groups")
        result.append({k: _path(path, directory) for k, path in row.items()})
    return result


def _number(value, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be integral")
    return value


def _spec(args, src, path):
    if not isinstance(src, dict) or not isinstance(src.get("prompt"), str) or not src["prompt"].strip():
        raise ValueError("A non-empty prompt is required")
    if src.get("enhance_prompt", False) is not False:
        raise ValueError("The resident runner preserves the supplied prompt. Disable enhancement.")

    def option(name, default=None):
        value = getattr(args, name, None)
        return value if value is not None else src.get(name, default)

    res = option("resolution", "540p")
    aspect = args.aspect or src.get("aspect_ratio", "9:16")
    if res not in ("540p", "720p") or aspect not in ("9:16", "16:9", "4:3", "3:4", "1:1", "21:9"):
        raise ValueError("Unsupported preset geometry")
    w, h, f = (option(k) for k in ("width", "height", "frames"))
    if args.geometry:
        if any(v is not None for v in (args.width, args.height, args.frames)):
            raise ValueError("Use --geometry or individual size options")
        w, h, f = args.geometry
    if (w is None) != (h is None):
        raise ValueError("Provide both width and height")
    if w is not None:
        if any(_number(v, "dimension", True) < 16 or v % 16 for v in (w, h)) or max(w, h) < 32:
            raise ValueError("VAE dimensions must be positive multiples of 16 and support four strips")
    if f is not None and _number(f, "frames", True) < 1:
        raise ValueError("frames must be positive")
    seconds = _number(option("seconds", 5.0), "seconds")
    fps = _number(option("fps", 12.5 if seconds >= 10 else 25.0), "fps")
    if seconds <= 0 or fps not in (12.5, 25.0):
        raise ValueError("Use a positive duration and 12.5 or 25 fps")
    cli_frames = bool(args.geometry) or args.frames is not None
    if f is not None and args.seconds is None and (cli_frames or "seconds" not in src):
        seconds = f / fps
    elif f is not None and abs(f - seconds * fps) > 1e-6:
        raise ValueError("Conflicting frames and seconds at the requested fps")
    seed = _number(option("seed", 121), "seed", True)
    image = option("image")
    if args.no_image:
        image = None
    elif not image and isinstance(src.get("images"), dict):
        image = src["images"].get(aspect)
    refs = _groups(src.get("reference_groups", []), path.parent)
    return dict(
        config=str(path),
        prompt=src["prompt"],
        image=_path(image, path.parent) if image is not None else None,
        reference_groups=refs,
        resolution=res,
        aspect_ratio=aspect,
        seconds=seconds,
        fps=float(fps),
        seed=seed,
        width=w,
        height=h,
        frames=f,
    )


def resolve_request_spec(args):
    path = Path(args.config).expanduser().resolve()
    return _spec(args, json.loads(path.read_text(encoding="utf-8-sig")), path)


def queue(args):
    if args.config:
        name = Path(args.run_dir).expanduser().name
        if not re.fullmatch("[a-zA-Z0-9_-]+", name):
            raise ValueError("Single-job output directory needs a path-safe run ID")
        return [(name, resolve_request_spec(args))]
    path = Path(args.jobs).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = raw.get("jobs") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty queue")
    result = []
    seen = set()
    for i, row in enumerate(rows):
        if isinstance(row, str):
            row = {"config": row}
        if not isinstance(row, dict):
            raise ValueError("Expected job object or request filename")
        name = row.get("id", f"job-{i:03d}")
        if not isinstance(name, str) or not re.fullmatch("[a-zA-Z0-9_-]+", name) or name.casefold() in seen:
            raise ValueError("Job IDs must be unique path-safe names")
        seen.add(name.casefold())
        origin = path
        if "config" in row:
            if set(row) - {"config", "id"}:
                raise ValueError("Use either an inline request or a config filename")
            origin = (path.parent / row["config"]).resolve()
            row = json.loads(origin.read_text(encoding="utf-8-sig"))
        result.append((name, _spec(args, row, origin)))
    return result


def resolve_schedule(args):
    if args.profile not in PROFILES:
        raise ValueError(f"Unsupported profile: {args.profile}")
    v14 = args.profile in V14_PROFILES
    v13_plus = args.profile in V13_PLUS
    v12_plus = args.profile in V12_PLUS
    legacy = args.profile == "v1.0"

    raw_preset = getattr(args, "preset", None)
    raw_solver = getattr(args, "solver", None)
    raw_steps = args.steps
    custom = args.step_schedule
    allow_uncalibrated = bool(getattr(args, "allow_uncalibrated", False))

    if not v14:
        if raw_preset is not None and raw_preset != "quality":
            raise ValueError("--preset draft/custom is only supported with --profile v1.4 or later")
        if raw_solver is not None and raw_solver != "euler":
            raise ValueError("Paired UniPC2 solver requires --profile v1.4 or later")
        args.preset = "quality"
        args.solver = "euler"
    else:
        args.preset = raw_preset or "quality"
        if args.preset not in PRESETS:
            raise ValueError(f"Unsupported preset: {args.preset}")
        if args.preset == "quality":
            if raw_solver is not None or raw_steps is not None or custom is not None:
                raise ValueError(
                    "Named preset 'quality' locks Euler 16-step schedule. "
                    "Pass --preset custom (and --allow-uncalibrated if needed) to override."
                )
            args.solver = "euler"
            args.steps = 16
        elif args.preset == "draft":
            if raw_solver is not None or raw_steps is not None or custom is not None:
                raise ValueError(
                    "Named preset 'draft' locks paired UniPC2 10-step schedule. "
                    "Pass --preset custom (and --allow-uncalibrated if needed) to override."
                )
            if args.cache_steps:
                raise ValueError("Named preset 'draft' disables MagCache (--cache-steps must be empty)")
            args.solver = "unipc2"
            args.steps = 10
            args.cache_steps = []
        else:
            args.solver = raw_solver or "euler"

    if args.solver not in SOLVERS:
        raise ValueError(f"Unsupported solver: {args.solver}")

    if custom is not None:
        if args.solver == "unipc2":
            raise ValueError("Paired UniPC2 uses its native log-SNR grid and cannot use --step-schedule")
        if args.steps is not None and args.steps != len(custom) - 1:
            raise ValueError("steps must match the number of schedule intervals")
        if (
            len(custom) < 2
            or custom[0] != 1
            or custom[-1] != 0
            or not all(math.isfinite(a) and a > b for a, b in zip(custom, custom[1:]))
        ):
            raise ValueError("The unshifted schedule must descend from 1 to 0")
        args.steps = len(custom) - 1
    if args.steps is None:
        args.steps = 10 if args.solver == "unipc2" else 16
    count = args.steps
    if count <= 0:
        raise ValueError("A positive step count is required")

    if v14 and args.preset == "custom":
        is_uncalibrated = (
            (args.solver == "euler" and (count != 16 or custom is not None))
            or (args.solver == "unipc2" and count not in (10, 12))
        )
        if is_uncalibrated and not allow_uncalibrated:
            raise ValueError(
                f"Uncalibrated schedule (solver={args.solver}, steps={count}) requires --allow-uncalibrated"
            )

    if args.limit is None:
        args.limit = count
    last = count - 1
    if args.no_sparse:
        args.keep_frac = 1.0
    if args.keep_frac == 1.0:
        args.attn_backend = args.sparse_backend = "bf16"
    if args.attn_backend is None:
        args.attn_backend = "bf16" if legacy else "sage"
    if args.sparse_backend is None:
        args.sparse_backend = {"v1.4": "a", "v1.3": "a", "v1.2": "a", "v1.1": "c1", "v1.0": "bf16"}[args.profile]
    if args.router is None:
        args.router = "ieee" if v12_plus else "base"
    if getattr(args, "moe_precision", None) is None:
        args.moe_precision = "int8" if v13_plus else "w4a16"
    if getattr(args, "vae_dtype", None) is None:
        args.vae_dtype = "bf16_conv" if v13_plus else "fp32"
    if args.dense_steps is None:
        if args.solver == "unipc2":
            if count <= 10:
                args.dense_steps = sorted({*range(min(count, 2)), last})
            elif count <= 12:
                args.dense_steps = sorted({*range(min(count, 3)), last})
            else:
                args.dense_steps = sorted({*range(min(count, 4)), last})
        else:
            args.dense_steps = sorted({*range(min(count, 4)), last})
    if args.exact_steps is None:
        args.exact_steps = sorted({*range(min(count, 2)), last})
    if args.tail_sage is None:
        args.tail_sage = 36 if v12_plus and count > 2 and args.attn_backend == "sage" else 0
    if args.protect_id_refs is None:
        args.protect_id_refs = not legacy and not args.protect_all_refs and args.keep_frac < 1
    if args.cache_steps is None:
        if args.solver == "unipc2":
            args.cache_steps = []
        else:
            args.cache_steps = (
                ([6, 8, 10, 12] if legacy else [6, 8, 10]) if count == 16 and custom is None else []
            )
    if args.solver == "unipc2" and args.cache_steps:
        raise ValueError("UniPC2 multistep state is incompatible with MagCache (--cache-steps must be empty)")
    if legacy and (args.protect_id_refs or args.attn_backend != "bf16" or args.sparse_backend != "bf16"):
        raise ValueError("The v1.0 preset uses BF16 attention")
    if not v12_plus and (args.sparse_backend == "a" or args.router != "base" or args.tail_sage):
        raise ValueError("Use v1.2, v1.3 or v1.4 for Path 1A, IEEE routing or tail Sage")
    if args.moe_precision not in ("int8", "w4a16"):
        raise ValueError("Unsupported MoE precision")
    if args.vae_dtype not in ("bf16_conv", "fp32"):
        raise ValueError("Unsupported VAE decoder dtype")
    if args.moe_precision == "int8" and (not v12_plus or args.router != "ieee" or args.router_tile != 8):
        raise ValueError("Protected INT8 MoE requires v1.2+ with IEEE tile-8 routing")
    args.local_q_bf16 = v14
    args.peer_qk = v14
    if v14 and args.preset == "quality":
        args.comparable_group = "quality-e16"
    elif v14 and args.preset == "draft":
        args.comparable_group = "draft-u10"
    elif v14:
        args.comparable_group = f"custom-{args.solver}-{count}"
    else:
        args.comparable_group = f"legacy-{args.profile}-{args.solver}-{count}"
    return args


def frame_count(seconds, fps):
    target = seconds * fps
    return round(target) if abs(target - round(target)) <= 1e-6 else math.ceil(target)


def geometry_lower_bound(spec):
    # Smallest preset pixel count in each tier. Text and references can only add tokens.
    pixels = (spec["width"] * spec["height"] if spec["width"] else
              {"540p": 512 * 896, "720p": 720 * 1280}[spec["resolution"]])
    n = spec["frames"] or frame_count(spec["seconds"], spec["fps"])
    tail = int(not spec["frames"] and spec["fps"] == 25)
    return (1 + max(0, (n - tail + 2) // 4)) * (pixels // 256)


def _validate_args(args, spec):
    if geometry_lower_bound(spec) > (MAX_INT8_MOE_TOKENS if args.moe_precision == "int8" else 262144):
        raise ValueError("Video geometry alone exceeds the CPU token budget")
    if not (0 < args.keep_frac <= 1 and 0 <= args.cache_thresh < 1):
        raise ValueError("Invalid attention fraction or cache threshold")
    n = args.steps
    stop = args.limit + args.probe_start
    if args.limit < 1 or args.probe_start < 0 or stop > n or (args.probe_start and stop == n):
        raise ValueError("Invalid probe or prefix")
    for values in (args.dense_steps, args.exact_steps, args.cache_steps):
        if len(set(values)) != len(values) or any(x < 0 or x >= n for x in values):
            raise ValueError("Step indices must be unique and within the schedule")
    edges = {*range(min(n, 2)), n - 1}
    if stop == n and not edges.issubset(args.dense_steps):
        raise ValueError("Full runs protect the first two and last steps")
    if args.profile != "v1.0" and not edges.issubset(args.exact_steps):
        raise ValueError("Preserve the boundary policy. Use --tail-sage to override the tail interior.")
    if args.tail_sage and (n < 3 or n - 1 not in args.dense_steps or args.attn_backend != "sage"):
        raise ValueError("Sage tail requires at least three steps, a dense final step, and Sage")
    if args.shard_dense and args.split_dtype != "bf16":
        raise ValueError("Dense sharding requires BF16 split weights")
    skips = set(args.cache_steps)
    if getattr(args, "solver", "euler") == "unipc2" and skips:
        raise ValueError("UniPC2 multistep state is incompatible with MagCache")
    if n == 16 and args.profile != "v1.0" and not skips.issubset({6, 8, 10}):
        raise ValueError("The calibrated 16-step profile permits skips only at 6, 8 and 10")
    if (
        len(skips) > 4
        or any(i < 4 or i >= n - 2 or i + 1 in skips for i in skips)
        or skips.intersection(args.dense_steps)
    ):
        raise ValueError("Use at most four isolated, unprotected middle steps")
    if args.save_artifacts and stop < n:
        raise ValueError("Save full artifacts only for complete runs")


def cleanup_reason(step, count, available_kib):
    """Zero-based transition points. The safety threshold applies to host UMA headroom."""
    if step in {2, 4, count - 1} and step > 0:
        return "phase"
    if available_kib is not None and available_kib < 6 * 2**20:
        return "low_uma"
    return None


def lockstep_cleanup_reason(step, count, min_available_kib, rank_memory):
    """A low-free rank must itself have reusable slack."""
    return cleanup_reason(step, count, min_available_kib) or (
        "global_low_memfree" if any(free < 8 * 2**20 and slack > 2 * 2**30
                                   for free, slack in rank_memory) else None
    )


def validate_recipe(recipe):
    if tuple(recipe) != ("irow", "irow", "i64", "i64"):
        raise ValueError(f"Unvalidated INT8 scale layout: {recipe}")
