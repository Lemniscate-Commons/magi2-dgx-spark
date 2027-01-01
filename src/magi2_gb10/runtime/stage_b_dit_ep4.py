"""T2V, I2V and multimodal references. Reuse released sequence geometry, noise streams and shifted Euler schedule."""

import argparse
import json
from magi2_gb10.runtime.startup import policy
import os
import re
import time
from magi2_gb10.paths import MODEL
from pathlib import Path

from magi2_gb10.runtime import sm121_magi2_modules as sm  # installs the attention adapter

# Import the upstream pipeline only after the attention adapter.
import torch
import torch.distributed as dist
from inference.infra import parallel
from inference.pipeline import pipeline as pipe


def host_stats():
    result = {}
    for file, keys in [
        ("/proc/meminfo", ["MemTotal", "MemFree", "MemAvailable", "SwapFree"]),
        ("/proc/vmstat", ["pswpin", "pswpout"]),
    ]:
        for line in Path(file).read_text().splitlines():
            k, n, *_ = line.split()
            k = k.rstrip(":")
            if k in keys:
                result[k] = int(n)
    return result


def geometry(cond, ec, args, device):
    import math

    w, h = getattr(args, "size", None) or pipe.SIZES[args.resolution][args.aspect]
    stride_t, stride_h, stride_w = ec.vae_stride
    if w % stride_w or h % stride_h:
        raise ValueError("Requested dimensions are not divisible by the VAE stride")
    frames = getattr(args, "frames", None)
    if frames is None:
        t, a = pipe.latent_lengths(args.seconds, args.fps, stride_t)
    else:
        t = 1 + math.ceil((frames - 1) / stride_t)
        a = math.ceil(frames * 44100 / (1024 * args.fps))
    req = cond.get("request")
    if req and (req["seconds"], req["fps"], req["resolution"], req["aspect_ratio"]) != (
        args.seconds,
        args.fps,
        args.resolution,
        args.aspect,
    ):
        raise ValueError("Stage A/B geometry mismatch")
    grid = (t, h // ec.vae_stride[1], w // ec.vae_stride[2])
    seq = pipe.Sequence(
        ec.data_proxy_config,
        grid=grid,
        fps=args.fps,
        stride=ec.vae_stride[0],
        audio_len=a,
        text=cond["text"].to(device),
        refs=pipe.References(
            images=[x.to(device) for x in cond.get("ref_images", [])],
            videos=[x.to(device) for x in cond.get("ref_videos", [])],
            audios=[x.to(device) for x in cond.get("ref_audios", [])],
            audio_parents=cond.get("audio_parents", []),
        ),
        device=device,
    )
    v = pipe.sample_noise((1, ec.z_dim, *grid), seed=args.seed, stream="base_video", device=device)[0]
    audio = pipe.sample_noise((1, a, 64), seed=args.seed, stream="base_audio", device=device)[0]
    return seq, v, audio


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--fps", type=float, choices=pipe.FRAME_RATES, default=12.5)
    p.add_argument("--resolution", choices=pipe.SIZES, default="540p")
    p.add_argument("--aspect", "--aspect-ratio", choices=pipe.ASPECT_RATIOS, default="16:9")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-dtype", choices=["bf16", "mxfp8"], default="bf16")
    p.add_argument(
        "--moe-backend",
        choices=["w4a16", "flashinfer_w4a4", "flashinfer_hybrid"],
        default="w4a16",
    )
    p.add_argument("--kv-allgather", action="store_true")
    p.add_argument("--cond", default="cond.pt")
    p.add_argument("--cond-list", nargs="+", help="condition files or one JSON job list")
    p.add_argument("--tag", default="")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--capture-layer02", action="store_true")
    args = p.parse_args()
    args.qk96 = policy().fuse_qk
    args.grouped_mm = "torch"
    if int(os.environ["WORLD_SIZE"]) != 4:
        raise ValueError("need EP4")
    torch.backends.cuda.matmul.allow_tf32 = False
    from magi2_gb10.runtime import cx7_ring

    cx7_ring.install(parallel)
    device = parallel.init_distributed()
    rank = dist.get_rank()
    try:
        root = MODEL / f"ep4_ready/rank{rank}"
        ec = sm.load_config(str(root / "base/config.json")).evaluation_config
        jobs = None
        if rank == 0:
            if args.cond_list and len(args.cond_list) == 1 and args.cond_list[0].endswith(".json"):
                jobs = json.loads(Path(args.cond_list[0]).read_text(encoding="utf-8-sig"))
            elif args.cond_list:
                jobs = [dict(cond=f, tag=Path(f).stem) for f in args.cond_list]
            else:
                jobs = [dict(cond=args.cond, tag=args.tag)]
            if not jobs or any(not re.fullmatch(r"[A-Za-z0-9_-]*", j["tag"]) for j in jobs):
                raise ValueError("invalid job tags")
            if len({j["tag"] for j in jobs}) != len(jobs):
                raise ValueError("duplicate job tags")
        jobs = parallel.broadcast_object(jobs)
        initial = host_stats()
        load_start = time.perf_counter()
        from magi2_gb10.runtime.stream_load import advise_magi

        advise_magi(MODEL)
        net = sm.load(root, rank, args.split_dtype, args.moe_backend, args.kv_allgather, device)
        torch.cuda.synchronize()
        dist.barrier()
        weights_allocated = torch.cuda.memory_allocated()
        load_s = time.perf_counter() - load_start
        print("load seconds", load_s, flush=True)
        from magi2_gb10.runtime.step_profile import StepProfile

        profile = StepProfile(net, parallel, sm.mag)
        after_load = host_stats()
        print(
            "after_load",
            after_load,
            "delta_swap_pages",
            after_load["pswpout"] - initial["pswpout"],
            flush=True,
        )
        for spec in jobs:
            if set(spec) - {
                "tag",
                "cond",
                "probe",
                "seconds",
                "fps",
                "resolution",
                "aspect",
                "seed",
                "moe_backend",
                "capture_layer02",
            }:
                raise ValueError(spec)
            job = argparse.Namespace(**(vars(args) | spec))
            if job.moe_backend != args.moe_backend and not (
                {job.moe_backend, args.moe_backend} <= {"flashinfer_w4a4", "flashinfer_hybrid"}
            ):
                raise ValueError("incompatible weight layout")
            for expert in net.modules():
                if isinstance(expert, sm.EP):
                    expert.backend = job.moe_backend
            run(
                job,
                ec,
                device,
                rank,
                net,
                profile,
                weights_allocated,
                load_s,
                initial,
                after_load,
            )
            torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()


def run(args, ec, device, rank, net, profile, weights_allocated, load_s, initial, after_load):
    cond = parallel.broadcast_object(
        torch.load(args.cond, weights_only=True, map_location="cpu") if not rank else None
    )
    if args.probe:
        cond.pop("request", None)
    seq, v, a = geometry(cond, ec, args, device)
    first = cond["first_frame"]
    if first is not None:
        first = first.to(device)
        if not (first.shape == v[:, :1].shape):
            raise ValueError('stage_b_dit_ep4: first.shape == v[:, :1].shape')
    print("geometry", seq.valid, seq.total, list(v.shape), list(a.shape), flush=True)
    torch.cuda.reset_peak_memory_stats()
    experts = [m for m in net.modules() if isinstance(m, sm.EP)]
    if args.moe_backend == "flashinfer_hybrid":
        # Ulysses concatenates four locally modality-sorted shards.
        sorted_ids = torch.cat([part.sort(stable=True).values for part in seq.modality.chunk(4)])
        indices = tuple(
            mask.nonzero().flatten() for mask in (sorted_ids == sm.mag.VIDEO, sorted_ids != sm.mag.VIDEO)
        )
        print("A4 eligible / A16 protected", list(map(len, indices)), flush=True)
        for expert in experts:
            expert.indices = indices
    if args.capture_layer02 and rank == 1:
        experts[0].capture = True
    records = []
    import threading

    stop = threading.Event()
    mins = host_stats()
    mins["free_bytes"] = torch.cuda.mem_get_info()[0]

    def sample():
        while not stop.wait(0.2):
            cur = host_stats()
            cur["free_bytes"] = torch.cuda.mem_get_info()[0]
            for key in ("MemFree", "MemAvailable", "SwapFree", "free_bytes"):
                mins[key] = min(mins[key], cur[key])

    watcher = threading.Thread(target=sample, daemon=True)
    watcher.start()
    tag = "-" + args.tag if args.tag else ""
    dest = Path(args.out_dir)
    dest.mkdir(exist_ok=True, parents=True)
    latent = dest / ("latents" + tag.replace("-", "_", 1) + ".pt")
    if args.tag and not args.probe and parallel.broadcast_object(latent.exists() if not rank else None):
        raise FileExistsError(latent)

    class Done(Exception):
        pass

    start = denoise_start = time.perf_counter()

    def timed(*inputs, **kwargs):
        nonlocal start
        if args.probe and len(records) == 2:
            raise Done()
        for expert in experts:
            expert.step = len(records)
        y = net(*inputs, **kwargs)
        if not torch.isfinite(y).all():
            raise ValueError(f"nonfinite prediction at step {len(records) + 1}")
        torch.cuda.synchronize()
        now = time.perf_counter()
        records.append(
            dict(
                step=len(records) + 1,
                **profile.report(),
                elapsed_s=now - start,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                free_bytes=torch.cuda.mem_get_info()[0],
                **host_stats(),
            )
        )
        row = records[-1]
        row["ms"] = row["elapsed_s"] * 1000
        row["remainder_ms"] = row["ms"] - sum(
            row.get(k + "_ms", 0.0) for k in ("attention", "moe", "dense", "comm")
        )
        row["swap_out_bytes"] = (row["pswpout"] - initial["pswpout"]) * os.sysconf("SC_PAGE_SIZE")
        print(args.tag, row, flush=True)
        path = dest / f"timings{tag}-rank{rank}.json"
        tmp = path.with_suffix(".part")
        tmp.write_text(
            json.dumps(
                dict(
                    initial=initial,
                    after_load=after_load,
                    sampled_min=mins,
                    weights_allocated=weights_allocated,
                    load_s=load_s,
                    options=vars(args),
                    rank=rank,
                    valid=seq.valid,
                    total=seq.total,
                    steps=records,
                ),
                indent=2,
            )
        )
        os.replace(tmp, path)
        if args.capture_layer02 and rank == 1 and len(records) == 1:
            torch.save(experts[0].sample.cpu(), dest / f"layer02{tag}-heads.pt")
            del experts[0].sample
        start = time.perf_counter()
        return y

    try:
        v, a = pipe.denoise(
            timed,
            seq,
            video=v,
            audio=a,
            first_frame=first,
            steps=16,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
        )
    except Done:
        dist.barrier()
        return
    finally:
        stop.set()
        watcher.join()
    torch.cuda.synchronize()
    print("denoise_s", time.perf_counter() - denoise_start, flush=True)
    if not rank:
        if first is not None and not torch.equal(v[:, :1], first.to(v)):
            raise ValueError("first frame changed")
        if not torch.isfinite(v).all() or not torch.isfinite(a).all():
            raise ValueError("nonfinite latents")
        torch.save(
            dict(video=v.cpu(), audio=a.cpu(), fps=args.fps, options=vars(args)),
            latent.with_suffix(".pt.part"),
        )
        os.replace(latent.with_suffix(".pt.part"), latent)
    dist.barrier()


if __name__ == "__main__":
    main()
