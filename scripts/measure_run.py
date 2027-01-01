"""Run a phase with a timeout. Linux memory and swap counters cover the whole host."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def sample():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemFree", "MemAvailable", "SwapFree"):
            mem[key] = int(value.split()[0])
    pages = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        key, count = line.split()
        if key in ("pswpin", "pswpout"):
            pages[key] = int(count)
    return mem, pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=int, choices=range(4))
    parser.add_argument("job", choices=("encode", "dit", "decode", "bench", "verify", "unified"))
    parser.add_argument("limit", type=int, help="timeout in seconds")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("timeout must be positive")
    base = Path(f"{args.job}-rank{args.rank}")
    pattern = f"nccl-{args.job}-*.log"
    log_dir = Path(os.environ["MAGI2_RUN_DIR"])
    if args.job == "unified":
        opts = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        opts.add_argument("--run-dir", type=Path, required=True)
        log_dir = opts.parse_known_args(args.args)[0].run_dir
    old = set(log_dir.glob(pattern))
    start = time.monotonic()
    initial, before = sample()
    low = initial.copy()
    script = Path(__file__).with_name("run_node.sh").resolve()
    with base.with_suffix(".log").open("x") as log:
        cmd = [
            "timeout",
            "-k",
            "15",
            str(args.limit),
            "bash",
            str(script),
            str(args.rank),
            args.job,
            *args.args,
        ]
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                current, _ = sample()
                low = {k: min(v, current[k]) for k, v in low.items()}
                time.sleep(0.2)
    final, after = sample()
    delta = {k: (after[k] - v) * os.sysconf("SC_PAGE_SIZE") for k, v in before.items()}
    logs = sorted(set(log_dir.glob(pattern)) - old)
    contents = "".join(p.read_text(errors="replace") for p in logs)
    data = dict(
        start_kib=initial,
        minimum_kib=low,
        end_kib=final,
        swap_delta_bytes=delta,
        wall_s=time.monotonic() - start,
        code=proc.returncode,
        nccl_logs=len(logs),
        ib_channels=contents.count("via NET/IB"),
        socket_fallback=("via NET/Socket" in contents or "Using network Socket" in contents)
        if logs
        else None,
    )
    base.with_suffix(".json").write_text(json.dumps(data, indent=2))
    print(args.job, args.rank, data, flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
