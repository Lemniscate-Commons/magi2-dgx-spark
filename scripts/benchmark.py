"""Launch the same three phases from each host. Only rank zero reads media."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]


def commands(config, aspect, rank, timeout, image=None):
    choice = aspect or config["aspect_ratio"]
    if config["resolution"] not in ("540p", "720p") or choice not in ("9:16", "16:9"):
        raise ValueError("unsupported geometry")
    if config["seconds"] <= 0 or config["fps"] not in (12.5, 25):
        raise ValueError("unsupported duration or frame rate")
    source = (REPO / (image or config["images"][choice])).resolve()
    common = [
        "--resolution",
        config["resolution"],
        "--aspect-ratio",
        choice,
        "--seconds",
        str(config["seconds"]),
        "--fps",
        str(config["fps"]),
        "--seed",
        str(config["seed"]),
    ]
    prefix = [sys.executable, str(REPO / "scripts/measure_run.py"), str(rank)]
    yield prefix + [
        "encode",
        str(timeout),
        "--prompt",
        config["prompt"],
        "--image",
        str(source),
        "--output",
        "cond.pt",
        *common,
    ]
    yield prefix + [
        "dit",
        str(timeout),
        "--cond",
        "cond.pt",
        "--moe-backend",
        "w4a16",
        "--split-dtype",
        "bf16",
        *common,
    ]
    if rank == 0:
        yield prefix + [
            "decode",
            str(timeout),
            "--input",
            "latents.pt",
            "--video-decoder",
            "wan",
            "--output",
            "output.mp4",
        ]


def rendezvous(rank, port, timeout):
    # Run a short-lived CPU group only after the preceding torchrun has exited.
    # A distinct child process releases all its memory before the next phase.
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=timeout),
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{port}",
    )
    try:
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs/sample_540p_i2av.example.json")
    parser.add_argument("--aspect", choices=("9:16", "16:9"))
    parser.add_argument("--image", type=Path, help="absolute or relative to repository root")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--timeout", type=int, default=7200, help="per phase in seconds")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.run_id) or args.timeout <= 0:
        parser.error("use a simple run ID and positive timeout")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    rank = int(os.environ["MAGI2_RANK"])
    port = int(os.environ["MASTER_PORT"])
    work = Path(os.environ["MAGI2_RUN_DIR"]) / args.run_id / f"rank{rank}"
    jobs = list(commands(config, args.aspect, rank, args.timeout, args.image))
    if args.dry_run:
        print(work)
        for job in jobs:
            print(shlex.join(job))
        return
    if rank == 0:
        source = Path(jobs[0][jobs[0].index("--image") + 1])
        if not source.is_file():
            parser.error(f"missing first frame {source}")
    work.mkdir(parents=True, exist_ok=False)
    for phase, job in enumerate(jobs):
        subprocess.run(job, check=True, cwd=work)
        if phase < 2:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--barrier",
                    str(rank),
                    str(port + phase + 1),
                    str(args.timeout),
                ],
                check=True,
                cwd=work,
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--barrier"]:
        rendezvous(*map(int, sys.argv[2:]))
    else:
        main()
