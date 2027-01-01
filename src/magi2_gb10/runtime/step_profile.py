"""Per-step CUDA events. Components are inclusive, except for communication
charged to its own bucket. Route and Path A subspans are not additive to the step.
"""

from collections import Counter, defaultdict
from functools import wraps


class _Launch:
    """Wrap only a Triton launch site. The compiled function is left intact."""

    def __init__(self, kernel, profile, name):
        self.kernel, self.profile, self.name = kernel, profile, name

    def __getitem__(self, grid):
        return self.profile.measure(self.kernel[grid], self.name)


class StepProfile:
    def __init__(self, net, parallel, mag, *, event_factory=None):
        if event_factory is None:
            import torch

            event_factory = torch.cuda.Event
        self._init(event_factory)
        from magi2_gb10.runtime import int8_moe, local_q, p0_route_fused, path_a
        from magi2_gb10.runtime import p0_kernels as p0
        from magi2_gb10.runtime import sparse_attn_sm121 as sparse

        try:
            self.wrap(p0_route_fused, "routing", "routed_w4")
            self.wrap(int8_moe, "fused", "routed_i8")
            self.wrap(sparse, "_select_blocks", "selector")
            self.wrap(path_a, "pack", "pack")
            self.wrap_kernel(path_a, "_sparse", "main")
            self.wrap(path_a, "dense_attention_with_sinks", "restore")
            for name in ("pre", "post_and_pre", "post_mix"):
                self.wrap(p0, name, "mhc")
            self.wrap(sparse, "sparse_attention_with_sinks", "flash")
            self.wrap(local_q, "flash_with_sinks_local", "flash")
            self.wrap(local_q, "issue_kv_gather", "kv_issue")
            self.wrap(local_q, "wait_kv_gather", "kv_wait")
            for layer in net.block.layers:
                self.wrap(layer.attention, "forward", "attention")
                self.wrap(layer.mlp, "forward", "moe" if hasattr(layer.mlp, "moe_mlp") else "dense")
            for name in ("seq_to_head", "head_to_seq", "gather_rows"):
                self.wrap(parallel, name, "comm")
        except BaseException:
            self.close()
            raise

    def _init(self, factory):
        self.event = factory
        self.spans = []
        self.scope = "other"
        self.originals = []

    @classmethod
    def empty(cls, event_factory):
        profile = cls.__new__(cls)
        profile._init(event_factory)
        return profile

    def close(self):
        for obj, attr, fn in reversed(self.originals):
            setattr(obj, attr, fn)
        self.originals.clear()
        self.spans.clear()

    def wrap_kernel(self, obj, attr, kind):
        fn = getattr(obj, attr)
        self.originals.append((obj, attr, fn))
        setattr(obj, attr, _Launch(fn, self, kind))

    def wrap(self, obj, attr, kind):
        fn = getattr(obj, attr)
        self.originals.append((obj, attr, fn))
        setattr(obj, attr, self.measure(fn, kind))

    def measure(self, fn, kind):
        @wraps(fn)
        def measured(*args, **kwargs):
            parent = self.scope
            start, end = self.event(enable_timing=True), self.event(enable_timing=True)
            start.record()
            self.scope = kind
            try:
                return fn(*args, **kwargs)
            finally:
                self.scope = parent
                end.record()
                self.spans.append((kind, parent, start, end))

        return measured

    def report(self):
        ms = defaultdict(float)
        counts = Counter()
        for kind, parent, start, end in self.spans:
            dt = start.elapsed_time(end)
            counts[kind] += 1
            ms[kind + "_ms"] += dt
            if kind in ("kv_issue", "kv_wait"):
                ms["comm_ms"] += dt
            if kind in ("kv_issue", "kv_wait", "comm") and parent != "other":
                ms[parent + "_ms"] -= dt
        for name in ("attention", "flash", "kv_wait", "selector", "pack", "main", "restore",
                     "routed_i8", "routed_w4"):
            ms[name + "_calls"] = counts[name]
            ms.setdefault(name + "_ms", 0.0)
        ms["kv_async_calls"] = counts["kv_issue"]
        ms["routed_ms"] = ms["routed_w4_ms"] + ms["routed_i8_ms"]
        ms["routed_calls"] = counts["routed_w4"] + counts["routed_i8"]
        self.spans.clear()
        return dict(ms)
