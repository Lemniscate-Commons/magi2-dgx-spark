"""Bind only the two flash_attn calls used by upstream, without modifying its code."""

import importlib.util
import sys
import types

import torch


def flash(q, k, v, softmax_scale=None, return_attn_probs=False):
    # ATen allocates its output internally. A single GQA call avoids KV replication and output concatenation.
    y, lse, *_ = torch.ops.aten._flash_attention_forward.default(
        q,
        k,
        v,
        None,
        None,
        q.size(1),
        k.size(1),
        0.0,
        False,
        False,
        scale=softmax_scale,
    )
    return (y, lse[:, :, : q.size(1)], None) if return_attn_probs else y


def install():
    if importlib.util.find_spec("flash_attn") is None:
        # Scope the alias to imports of MAGI modules; HF must not detect a fake package.
        shim = types.ModuleType("flash_attn")
        shim.flash_attn_func = flash
        sys.modules["flash_attn"] = shim
        try:
            importlib.import_module("inference.model.magi2")
            importlib.import_module("inference.model.ear_vae")
        finally:
            del sys.modules["flash_attn"]
