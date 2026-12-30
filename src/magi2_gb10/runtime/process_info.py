# SPDX-License-Identifier: Apache-2.0
"""Probe the process actually being used by the distributed worker."""

import ctypes
import os
from pathlib import Path

NCCL_VERSION = 23102


class _LibraryInfo(ctypes.Structure):
    _fields_ = [
        ("filename", ctypes.c_char_p),
        ("base", ctypes.c_void_p),
        ("symbol", ctypes.c_char_p),
        ("symbol_address", ctypes.c_void_p),
    ]


def bound_nccl(torch):
    # A second copy can be visible in /proc/self/maps. Query the actual
    # process symbol after LD_PRELOAD instead of opening the requested file.
    process = ctypes.CDLL(None)
    try:
        get_version = process.ncclGetVersion
    except AttributeError as exc:
        raise RuntimeError("Set MAGI2_NCCL_LIBRARY to the tested NCCL shared library") from exc
    source = _LibraryInfo()
    version = ctypes.c_int()
    if not process.dladdr(ctypes.cast(get_version, ctypes.c_void_p), ctypes.byref(source)):
        raise RuntimeError("Cannot identify the NCCL symbol provider")
    if get_version(ctypes.byref(version)) != 0 or version.value != NCCL_VERSION:
        raise RuntimeError(f"NCCL 2.31.2 is required, detected code {version.value}")
    selected = Path(os.fsdecode(source.filename)).resolve(strict=True)
    requested = os.environ.get("MAGI2_NCCL_LIBRARY")
    if requested and not selected.samefile(requested):
        raise RuntimeError("NCCL symbol provider differs from MAGI2_NCCL_LIBRARY")
    return {
        "nccl_code": version.value,
        "nccl_provider": str(selected),
        "torch_nccl_report": list(torch.cuda.nccl.version()),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
    }


def prepare(torch, sm, current):
    from magi2_gb10.runtime.rotation12 import matrix

    device = torch.device("cuda", torch.cuda.current_device())
    initial = torch.cuda.memory_allocated()
    tile = torch.ones((128, 128), device=device, dtype=torch.bfloat16)
    result = torch.mm(tile, tile)
    if not bool((result == 128).all()):
        raise RuntimeError("GEMM sanity check failed")
    del tile, result
    blas = torch.cuda.memory_allocated()
    lut = sm.byte_table(device)
    rot = matrix(device, 1) if current else None
    return {
        "initial": initial,
        "blas_bytes": blas - initial,
        "lookup_bytes": lut.nbytes,
        "rotation_bytes": rot.nbytes if rot is not None else 0,
        "preload_allocated": torch.cuda.memory_allocated(),
    }


def usage():
    def counter(name, key):
        with open("/proc/" + name, encoding="ascii") as f:
            return int(next(line.split()[1] for line in f if line.startswith(key)))

    return counter("meminfo", "MemAvailable:"), counter("vmstat", "pswpout ")
