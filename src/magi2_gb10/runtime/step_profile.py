"""CUDA event spans on the calling stream. Collective spans include layout and wait."""

from collections import defaultdict
import torch


class StepProfile:
    def __init__(self, net, parallel, mag):
        self.spans = []
        self.scope = "other"
        self.wrap(net.block.layers[2], "forward", "layer02")
        for layer in net.block.layers:
            self.wrap(layer.attention, "forward", "attention")
            self.wrap(layer.mlp, "forward", "moe" if hasattr(layer.mlp, "moe_mlp") else "dense")
        for name in ("seq_to_head", "head_to_seq", "gather_rows"):
            self.wrap(parallel, name, "comm")
        self.wrap(mag, "flash_attn_func", "flash")

    def wrap(self, obj, attr, kind):
        fn = getattr(obj, attr)

        def measured(*a, **kw):
            parent = self.scope
            self.scope = kind
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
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
            if kind == "comm" and parent != "other":
                ms[parent + "_ms"] -= dt
        self.spans.clear()
        return dict(ms)
