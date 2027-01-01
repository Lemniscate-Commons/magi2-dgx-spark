# SPDX-License-Identifier: Apache-2.0
"""Load the actual sharded experts and original split for an isolated layer-02 test."""

import math
import time
from types import SimpleNamespace

import torch as t
from safetensors import safe_open

from magi2_gb10.paths import MODEL


def cos(x, y):
    if x.shape != y.shape or not x.numel():
        raise ValueError("Expected matching nonempty tensors")
    u = v = w = 0.0
    for a, b in zip(x.split(4096), y.split(4096)):
        af = a.double().flatten()
        bf = b.double().flatten()
        u += float(t.dot(af, bf))
        v += float(t.dot(af, af))
        w += float(t.dot(bf, bf))
    if not all(map(math.isfinite, (u, v, w))) or min(v, w) <= 0:
        raise ValueError("Cosine requires finite nonzero norms")
    return min(1.0, max(-1.0, u / (v * w) ** 0.5))


def timed(fn):
    t.cuda.synchronize()
    tick = time.perf_counter()
    z = fn()
    t.cuda.synchronize()
    return z, (time.perf_counter() - tick) * 1000


def layer2(rank, dev, root=MODEL):
    """Read just layer 2 and independently validate the local router partition."""
    from magi2_gb10.runtime import sm121_magi2_modules as sm

    if rank not in range(4):
        raise ValueError("Rank must be 0..3")
    r = root / f"ep4_ready/rank{rank}"
    net = sm.build(
        rank,
        split="bf16",
        indirect=True,
        local_router=True,
        fused=True,
        config=r / "base/config.json",
    )
    layer = r / "quant_46/layer_02"
    targets = {k: v for k, v in net.state_dict().items() if k.startswith("block.layers.2.")}
    shared = layer / "shared_dense_mxfp8.safetensors"
    sm.stream(
        net,
        [
            shared,
            layer / f"rank{rank}_moe_nvfp4.safetensors",
            layer / "split_linear_bf16.safetensors",
        ],
        targets,
        dev,
        True,
        rank=rank,
    )
    m = net.block.layers[2].mlp.moe_mlp
    ref = SimpleNamespace(
        head_start=m.head_start,
        local_heads=4,
        d_head=512,
        num_experts=256,
        top_k=8,
        route_scale=m.route_scale,
    )
    with safe_open(str(shared), framework="pt", device="cpu") as f:
        keys = "block.layers.2.mlp.moe_mlp.router."
        ref.router = SimpleNamespace(
            weight=f.get_tensor(keys + "weight").to(dev),
            expert_bias=f.get_tensor(keys + "expert_bias").to(dev),
        )
    if not (t.equal(m.router.weight, ref.router.weight.chunk(4)[rank])):
        raise ValueError('layer_utils: t.equal(m.router.weight, ref.router.weight.chunk(4)[rank])')
    if not (t.equal(m.router.expert_bias, ref.router.expert_bias.chunk(4)[rank])):
        raise ValueError('layer_utils: t.equal(m.router.expert_bias, ref.router.expert_bias.chunk(4)[rank])')
    return net.block.layers[2], m, ref
