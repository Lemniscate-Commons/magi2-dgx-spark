"""Strict safetensors streaming. Two event-fenced pinned slots, no weight mmap."""

import json
from magi2_gb10.runtime.provenance import check_open
from magi2_gb10.runtime.startup import policy
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn

CHUNK = 64 << 20
PAGE = os.sysconf("SC_PAGE_SIZE")
TYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E4M3FN": torch.float8_e4m3fn,
}


def plan(files, targets, skip, rank=None, dense=False):
    for path in files:
        with open(path, "rb", buffering=0) as f:
            size = struct.unpack("<Q", f.read(8))[0]
            if not 2 <= size <= 100_000_000:
                raise ValueError(path)
            spec = json.loads(f.read(size))
            spec.pop("__metadata__", None)
            cursor = 0
            for key, meta in sorted(spec.items(), key=lambda kv: kv[1]["data_offsets"]):
                lo, hi = meta["data_offsets"]
                if lo != cursor or hi < lo:
                    raise ValueError((path, key))
                cursor = hi
                if skip and ".split_linear.weight.mxfp8_" in key:
                    continue
                if (
                    dense
                    and path.parent.name == "base"
                    and key.endswith(".weight")
                    and (key + ".mxfp8_weight") in targets
                ):
                    if meta["dtype"] != "BF16" or meta["shape"] != list(
                        targets[key + ".mxfp8_weight"].shape
                    ):
                        raise ValueError("Unexpected dense source")
                    continue
                t = targets.pop(key)
                if rank is not None and key.endswith(
                    (".moe_mlp.router.weight", ".moe_mlp.router.expert_bias")
                ):
                    if (
                        not 0 <= rank < 4
                        or meta["shape"] != [4096, *t.shape[1:]]
                        or t.shape[0] != 1024
                        or hi - lo != 4 * t.nbytes
                    ):
                        raise ValueError("Bad router shard")
                    lo += rank * t.nbytes
                    hi = lo + t.nbytes
                    meta["shape"] = list(t.shape)

                if (
                    list(t.shape) != meta["shape"]
                    or TYPES[meta["dtype"]] != t.dtype
                    or hi - lo != t.nbytes
                ):
                    raise ValueError((key, t, meta))
                yield path, key, t, lo + size + 8, hi + size + 8
            if cursor + size + 8 != os.fstat(f.fileno()).st_size:
                raise ValueError(path)
    if targets:
        raise ValueError(list(targets))


def advise_magi(root):
    # Prior encoder/decoder and validation runs can leave several GiB resident.
    # Only clean, file-backed MAGI pages are eligible. Never drop global caches.
    for pat in (
        "base/*.safetensors",
        "text_encoder/*.safetensors",
        "vae/*.pth",
        "turbo_vae/*.safetensors",
        "ep4_ready/rank*/**/*.safetensors",
        "quant_46/layer_*/*.safetensors",
        "ear_vae/**/*",
    ):
        for path in root.glob(pat):
            if not path.is_file():
                continue
            with path.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def stream(model, files, targets, device, skip, rank=None, dense=False, book=None, inventory=None):
    direct_bytes = buffered_bytes = 0
    entries = list(plan(files, targets, skip, rank, dense))
    if book is not None:
        entries = list(book.slices(entries))
    stream = torch.cuda.Stream(device=device)
    workers = policy().io_threads
    direct = policy().io_direct
    if not (workers in (1, 2, 4, 8)):
        raise ValueError('stream_load: workers in (1, 2, 4, 8)')

    def pinned():
        raw = torch.empty(CHUNK + 2 * PAGE, dtype=torch.uint8, pin_memory=True)
        begin = -raw.data_ptr() % PAGE
        return raw[begin : begin + CHUNK + PAGE]

    buffers = [pinned(), pinned()]
    fences = [torch.cuda.Event() for _ in buffers]
    views = [memoryview(b.numpy()) for b in buffers]

    def read(fd, dst, offset):
        while len(dst):
            got = os.preadv(fd, [dst], offset)
            if not got:
                raise EOFError(offset)
            dst = dst[got:]
            offset += got

    def submit(fd, offset, n, i, use_direct):
        fences[i].synchronize()
        prefix = offset % PAGE if use_direct else 0
        size = n + prefix
        if use_direct:
            size = (size + PAGE - 1) // PAGE * PAGE
        # For O_DIRECT full chunks ending at EOF the last aligned I/O can
        # be short. Small tails and boundary chunks use the buffered fd.
        step = CHUNK // workers if n == CHUNK else size
        jobs = [
            pool.submit(
                read, fd, views[i][j : min(j + step, size)], offset - prefix + j
            )
            for j in range(0, size, step)
        ]
        for future in jobs:
            future.result()
        lo = offset // PAGE * PAGE
        os.posix_fadvise(
            fd,
            lo,
            ((offset + n + PAGE - 1) // PAGE) * PAGE - lo,
            os.POSIX_FADV_DONTNEED,
        )
        return prefix

    def blocks():
        from itertools import groupby

        for path, group in groupby(entries, lambda e: e[0]):
            with open(path, "rb", buffering=0) as f:
                dfd = os.open(path, os.O_RDONLY | os.O_DIRECT) if direct else None
                try:
                    check_open(path, f.fileno(), inventory)
                    if dfd is not None:
                        check_open(path, dfd, inventory)
                    end = os.fstat(f.fileno()).st_size
                    for _, key, t, lo, hi in group:
                        for offset in range(lo, hi, CHUNK):
                            n = min(CHUNK, hi - offset)
                            use_direct = (
                                direct and n >= 1048576 and offset + n + PAGE <= end
                            )
                            yield (
                                dfd if use_direct else f.fileno(),
                                key,
                                t,
                                offset,
                                offset - lo,
                                n,
                                use_direct,
                            )
                    check_open(path, f.fileno(), inventory)
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    if dfd is not None:
                        os.close(dfd)

    # Enqueue one slot while the other is in flight. Allocate on the compute
    # stream so the caching allocator can reuse memory outside the loader.
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        ThreadPoolExecutor(max_workers=1) as reader,
    ):
        for j, (fd, key, t, off, pos, n, use_direct) in enumerate(blocks()):
            if use_direct:
                direct_bytes += n
            else:
                buffered_bytes += n
            i = j % 2
            future = reader.submit(submit, fd, off, n, i, use_direct)
            if pos == 0 and book is not None and key in book.loaded:
                dest = book.loaded[key]
                if not (dest is t and dest.dtype == torch.uint8):
                    raise ValueError('stream_load: dest is t and dest.dtype == torch.uint8')
                stream.wait_stream(torch.cuda.current_stream())
            elif pos == 0:
                path, attr = key.rsplit(".", 1)
                mod = model.get_submodule(path)
                value = torch.empty_like(t, device=device)
                if attr in mod._parameters:
                    value = nn.Parameter(value, requires_grad=False)
                setattr(mod, attr, value)
                dest = value.view(torch.uint8).reshape(-1)
                stream.wait_stream(torch.cuda.current_stream())
            prefix = future.result()
            with torch.cuda.stream(stream):
                dest[pos : pos + n].copy_(
                    buffers[i][prefix : prefix + n], non_blocking=True
                )
                fences[i].record()
    stream.synchronize()
    global streamed
    streamed = {"direct_bytes": direct_bytes, "buffered_bytes": buffered_bytes}
    if direct and direct_bytes == 0:
        raise RuntimeError("O_DIRECT required when MAGI_IO_DIRECT=1")
    if not direct:
        print("WARNING: MAGI_IO_DIRECT=0; falling back to buffered preadv", flush=True)
    print("IO byte counts", direct_bytes, buffered_bytes, flush=True)
    print("streamed bytes", sum(e[2].nbytes for e in entries), flush=True)
