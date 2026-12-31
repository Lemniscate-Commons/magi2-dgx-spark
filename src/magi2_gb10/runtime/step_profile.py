"""CUDA event spans on the calling stream. Collective spans include layout and wait."""

from collections import defaultdict

import torch


class StepProfile:
    def __init__(self, net, parallel, mag):
        self.spans = []
        self.scope = "other"
        self.originals = []
        from magi2_gb10.runtime import p0_kernels as p0
        from magi2_gb10.runtime import p0_route_fused

        self.wrap(p0_route_fused, "routing", "routed")
        from magi2_gb10.runtime import sparse_attn_sm121 as sparse

        for name in ("pre", "post_and_pre", "post_mix"):
            self.wrap(p0, name, "mhc")
        self.wrap(sparse, "sparse_attention_with_sinks", "flash")
        from magi2_gb10.runtime import local_q

        self.wrap(local_q, "flash_with_sinks_local", "flash")
        self.wrap(local_q, "issue_kv_gather", "kv_issue")
        self.wrap(local_q, "wait_kv_gather", "kv_wait")
        for layer in net.block.layers:
            self.wrap(layer.attention, "forward", "attention")
            self.wrap(
                layer.mlp,
                "forward",
                "moe" if hasattr(layer.mlp, "moe_mlp") else "dense",
            )
        for name in ("seq_to_head", "head_to_seq", "gather_rows"):
            self.wrap(parallel, name, "comm")

    def close(self):
        for obj, attr, fn in reversed(self.originals):
            setattr(obj, attr, fn)
        self.originals.clear()
        self.spans.clear()

    def wrap(self, obj, attr, kind):
        fn = getattr(obj, attr)
        self.originals.append((obj, attr, fn))

        def measured(*a, **kw):
            parent = self.scope
            self.scope = kind
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            try:
                return fn(*a, **kw)
            finally:
                end.record()
                self.spans.append((kind, parent, start, end))
                self.scope = parent

        setattr(obj, attr, measured)

    def report(self):
        ms = defaultdict(float)
        for kind, parent, start, end in self.spans:
            dt = start.elapsed_time(end)
            ms[kind + "_ms"] += dt
            if kind in ("kv_issue", "kv_wait"):
                ms["comm_ms"] += dt
                if parent != "other":
                    ms[parent + "_ms"] -= dt
            elif kind == "comm" and parent != "other":
                ms[parent + "_ms"] -= dt
        ms["attention_calls"] = sum(k == "attention" for k, *_ in self.spans)
        ms["flash_calls"] = sum(k == "flash" for k, *_ in self.spans)
        ms["kv_async_calls"] = sum(k == "kv_issue" for k, *_ in self.spans)
        ms["kv_wait_calls"] = sum(k == "kv_wait" for k, *_ in self.spans)
        self.spans.clear()
        return dict(ms)
