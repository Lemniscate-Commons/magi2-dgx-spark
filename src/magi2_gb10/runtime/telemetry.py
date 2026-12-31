import json
import os
import socket
import threading
import time
from pathlib import Path

import torch


def snap():
    row = {"timestamp_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
    for file, keys in (
        ("meminfo", ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree")),
        (
            "vmstat",
            (
                "pswpout",
                "pswpin",
                "pgscan_kswapd",
                "pgscan_direct",
                "pgsteal_kswapd",
                "pgsteal_direct",
            ),
        ),
    ):
        for line in Path("/proc", file).read_text().splitlines():
            k, v, *_ = line.split()
            k = k.rstrip(":")
            if k in keys:
                row[k] = int(v)
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmSwap:", "VmRSS:")):
            row["process_" + line.split(":")[0]] = int(line.split()[1])
    free, total = torch.cuda.mem_get_info()
    row.update(
        SwapUsed=row["SwapTotal"] - row["SwapFree"],
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        max_allocated=torch.cuda.max_memory_allocated(),
        max_reserved=torch.cuda.max_memory_reserved(),
        cudaMemGetInfo={"free": free, "total": total},
    )
    pins = torch.cuda.memory.host_memory_stats()
    row["pinned_bytes"] = pins.get("allocated_bytes.current")
    row["active_pinned_bytes"] = pins.get("active_bytes.current")
    return row


class Trace:
    def __init__(self, rank, path=None):
        self.path = Path(path) if path is not None else Path(os.environ.get("MAGI2_RUN_DIR", ".")) / f"uma-rank{rank}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {
            "rank": rank,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "page_bytes": os.sysconf("SC_PAGE_SIZE"),
            "units": "meminfo/SwapUsed KiB, pswp counters pages, PyTorch/CUDA bytes",
            "poll_s": 0.05,
            "env": {
                k: os.getenv(k)
                for k in (
                    "MAGI_IO_DIRECT",
                    "GLOO_SOCKET_IFNAME",
                    "NCCL_NET",
                    "NCCL_IB_HCA",
                    "MAGI_FUSE_QK",
                )
            },
            "jobs": [],
        }
        self.data["initial"] = snap()
        self.flush()

    def flush(self):
        tmp = self.path.with_suffix(".part")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)

    def begin(self, tag):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.event = threading.Event()
        self.job = {"tag": tag, "start": snap(), "samples": 0}
        self.error = None
        self.observe(self.job["start"])
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def observe(self, row):
        self.job["samples"] += 1
        if row["pswpout"] != self.job["start"]["pswpout"]:
            self.job.setdefault("first_new_pswpout_sample", row)
        for name, key in [
            ("peak_uma", lambda r: -r["MemAvailable"]),
            ("min_free", lambda r: -r["MemFree"]),
            ("peak_observed_allocated", lambda r: r["allocated"]),
            ("min_cuda", lambda r: -r["cudaMemGetInfo"]["free"]),
            ("peak_process_swap", lambda r: r.get("process_VmSwap", 0)),
            ("peak_swap", lambda r: r["SwapUsed"]),
        ]:
            if name not in self.job or key(row) > key(self.job[name]):
                self.job[name] = row

    def sample(self):
        try:
            while not self.event.wait(0.05):
                self.observe(snap())
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            self.error = e

    def end(self):
        self.event.set()
        self.thread.join()
        if self.error:
            raise self.error
        self.job["end"] = snap()
        self.observe(self.job["end"])

    def idle(self):
        self.job["hot_idle"] = snap()
        if self.job["tag"] == "load":
            self.data["cold_idle"] = self.job["hot_idle"]
        self.job["wall_s"] = (
            self.job["end"]["monotonic_ns"] - self.job["start"]["monotonic_ns"]
        ) * 1e-9
        for k in ("pswpin", "pswpout"):
            self.job["delta_" + k] = self.job["hot_idle"][k] - self.job["start"][k]
        self.data["jobs"].append(self.job)
        self.flush()
        print("HOT_IDLE", self.job["tag"], self.job["hot_idle"], flush=True)
