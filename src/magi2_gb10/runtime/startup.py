"""Immutable launch options. No CUDA imports or per-layer environment reads."""
from typing import NamedTuple
import os
import re
from pathlib import Path


class Policy(NamedTuple):
    fuse_qk: bool
    io_threads: int
    io_direct: bool


def read_policy(env):
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        for setting in env.get(key, "").lower().split(","):
            if "expandable_segments" in setting and not re.fullmatch(
                r"\s*expandable_segments\s*:\s*false\s*", setting
            ):
                raise ValueError(f"{key}: expandable_segments is unsafe for RoCE")
    def flag(key):
        value = env.get(key, "1")
        if value not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        return value == "1"

    workers = env.get("MAGI_IO_THREADS", "4")
    if workers not in ("1", "2", "4", "8"):
        raise ValueError("MAGI_IO_THREADS must be 1, 2, 4 or 8")
    return Policy(flag("MAGI_FUSE_QK"), int(workers), flag("MAGI_IO_DIRECT"))


# Standalone stages use the same immutable process-wide snapshot.
_frozen = None


def policy():
    global _frozen
    if _frozen is None:
        _frozen = read_policy(os.environ)
    return _frozen


def transport(path=None):
    if path is None:
        pattern = os.getenv("NCCL_DEBUG_FILE")
        if not pattern:
            return {"ib_channels": None, "socket_fallback": None}
        import socket
        path = Path(pattern.replace("%h", socket.gethostname().split(".")[0]).replace("%p", str(os.getpid())))
    data = path.read_text(errors="replace")
    if "via NET/Socket" in data or "Using network Socket" in data:
        raise RuntimeError("NCCL Socket fallback")
    return {"ib_channels": data.count("via NET/IB"), "socket_fallback": False}
