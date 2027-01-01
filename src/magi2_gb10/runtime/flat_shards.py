"""Read-only layer streaming with one shared, byte-aligned NCCL gather buffer.

All transformer weight views alias the same scratch storage. Only the group
activated on this CUDA stream is valid. This is an inference-only container.
"""

from __future__ import annotations
import hashlib
import json
import torch
import torch.distributed as dist

GROUPS = ("pre", *range(40), "post")
SKIPPED = ("pre", 0, 39, "post")


def group_of(key):
    if key.startswith("pre_adapter."):
        return "pre"
    if key.startswith("post_adapter."):
        return "post"
    if not key.startswith("block.layers."):
        raise ValueError(key)
    if ".moe_mlp." in key:
        if not any(x in key for x in (".W_gate_up.", ".W_down.", ".router.")):
            raise ValueError(key)
        return None
    return int(key.split(".")[2])


def align(n, m):
    return (n + m - 1) // m * m


class FlatShards:
    def __init__(self, targets, rank, device, manifest_sha256=None):
        if dist.get_world_size() != 4 or dist.get_rank() != rank:
            raise RuntimeError("4 NCCL ranks required")
        self.rank = rank
        self.device = device
        self.spec = {}
        self.layout = {}
        self.index = []
        self.events = []
        cursor = 0
        padding = 0
        for group in GROUPS:
            offset = 0
            keys = sorted(k for k in targets if group_of(k) == group)
            if not keys:
                raise ValueError(("empty group", group))
            raw = 0
            for k in keys:
                meta = targets[k]
                if not meta.is_meta or not meta.is_contiguous():
                    raise ValueError(k)
                offset = align(offset, 16)
                self.spec[k] = (
                    group,
                    offset,
                    meta.nbytes,
                    meta.dtype,
                    tuple(meta.shape),
                )
                self.index.append(
                    (k, group, offset, meta.nbytes, str(meta.dtype), tuple(meta.shape))
                )
                raw += meta.nbytes
                offset += meta.nbytes
            # Keep both input and scratch views 16-byte aligned on each rank.
            unit = align(offset, 64) // 4
            self.layout[group] = (cursor, unit)
            cursor += unit
            padding += unit * 4 - raw
        canonical = json.dumps(self.index, separators=(",", ":")).encode()
        self.signature = hashlib.sha256(canonical).hexdigest()
        checks = [None] * 4
        dist.all_gather_object(checks, (self.signature, manifest_sha256))
        if len(set(checks)) != 1:
            raise RuntimeError("Shard plans disagree across ranks")
        self.shards = torch.zeros(cursor, device=device, dtype=torch.uint8)
        self.capacity = max(4 * t[1] for t in self.layout.values())
        self.padding = padding
        self.loaded = {}
        self.loaded_bytes = 0
        self.private_bytes = sum(
            t.nbytes for k, t in targets.items() if k not in self.spec
        )
        self.current = None
        self.group_bytes = sum(t[2] for t in self.spec.values())
        if not (4 * self.shards.nbytes == self.group_bytes + padding):
            raise ValueError("Shard length mismatch")

    def slices(self, entries):
        # Intersect the safetensor payload with this rank's fourth before
        # issuing I/O. No non-owned shard or full weight exists on the device.
        expected = 0
        for path, key, t, lo, hi in entries:
            if key not in self.spec:
                yield path, key, t, lo, hi
                continue
            group, off, size, _, _ = self.spec[key]
            if not (hi - lo == t.nbytes == size):
                raise ValueError('flat_shards: hi - lo == t.nbytes == size')
            origin, unit = self.layout[group]
            start = unit * self.rank
            a, b = max(start, off), min(start + unit, off + size)
            if b <= a:
                continue
            dst = self.shards.narrow(0, origin + a - start, b - a)
            self.loaded[key] = dst
            self.loaded_bytes += b - a
            expected += dst.nbytes
            yield path, key, dst, lo + (a - off), lo + (b - off)
        if (
            expected > self.shards.numel()
            or self.shards.numel() - expected > self.padding
        ):
            raise ValueError("Incomplete shard")

    def bind(self, net):
        self.scratch = torch.empty(self.capacity, dtype=torch.uint8, device=self.device)
        for key, (group, off, n, dtype, shape) in self.spec.items():
            path, attr = key.rsplit(".", 1)
            parent = net.get_submodule(path)
            view = self.scratch.narrow(0, off, n).view(dtype).view(shape)
            if not (view.is_contiguous() and view.data_ptr() % 16 == 0):
                raise ValueError('flat_shards: view.is_contiguous() and view.data_ptr() % 16 == 0')
            if attr in parent._parameters:
                view = torch.nn.Parameter(view, requires_grad=False)
            elif attr not in parent._buffers:
                raise KeyError(key)
            setattr(parent, attr, view)
        self.loaded.clear()
        self.stream_id = torch.cuda.current_stream().cuda_stream
        self.events = []
        net._shard_book = self

    def owned(self, net):
        for key, t in (*net.named_parameters(), *net.named_buffers()):
            if key in self.spec:
                spec = self.spec[key]
                if (
                    t.data_ptr() != self.scratch.data_ptr() + spec[1]
                    or t.nbytes != spec[2]
                ):
                    raise RuntimeError("Shard binding changed: " + key)
            else:
                yield t
        yield self.shards

    def enter(self, group):
        if (
            torch.cuda.current_stream().cuda_stream != self.stream_id
            or torch.is_grad_enabled()
        ):
            raise RuntimeError("Single inference stream required")
        pos, n = self.layout[group]
        src = self.shards.narrow(0, pos, n)
        out = self.scratch.narrow(0, 0, 4 * n)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        dist.all_gather_into_tensor(out, src, async_op=False)
        end.record()
        self.events.append((group, start, end))
        self.current = group

    def timings(self, skipped=False):
        expected = SKIPPED if skipped else GROUPS
        if tuple(k for k, *_ in self.events) != expected:
            raise RuntimeError(
                ("Unexpected weight gather order", list(g for g, *_ in self.events))
            )
        ms = [a.elapsed_time(b) for _, a, b in self.events]
        sent = sum(self.layout[g][1] * 3 for g in expected)
        self.events.clear()
        return dict(
            weight_gather_calls=len(expected),
            weight_gather_ms=sum(ms),
            weight_gather_bytes_per_rank=sent,
            weight_gather_groups=list(expected),
            weight_gather_layer_ms=ms,
        )

    def info(self):
        return dict(
            layout_sha256=self.signature,
            all_groups=list(GROUPS),
            tensors=len(self.spec),
            group_bytes={str(k): v[1] * 4 for k, v in self.layout.items()},
            private_bytes=self.private_bytes,
            shard_resident=self.shards.nbytes,
            scratch_bytes=self.capacity,
            source_shared_bytes=self.group_bytes,
            padding_all_ranks=self.padding,
            read_rank_bytes=self.loaded_bytes,
            transport="NCCL synchronous uint8 all_gather_into_tensor",
        )
