"""Distributed CPU reference for the optional KV-only collective, including padding."""

import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from magi2_gb10.runtime import sm121_magi2_modules as sm
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from inference.model import magi2 as mag


def small_flash(q, k, v, softmax_scale, return_attn_probs):
    if not (return_attn_probs and max(q.size(1), k.size(1)) < 128):
        raise AssertionError('test_sp: return_attn_probs and max(q.size(1), k.size(1)) < 128')
    q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))
    rep = q.size(1) // k.size(1)
    logits = q @ k.repeat_interleave(rep, 1).transpose(-2, -1) * softmax_scale
    return (
        (logits.softmax(-1) @ v.repeat_interleave(rep, 1)).transpose(1, 2).bfloat16(),
        logits.logsumexp(-1),
        None,
    )


@torch.no_grad()
def worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=4)
    try:
        torch.manual_seed(922)
        cfg = SimpleNamespace(hidden_size=96, head_dim=16, num_heads_q=8, num_heads_kv=4)
        for modalities in [1, 3]:
            att = mag.Attention(cfg, modalities).eval()
            for p in att.parameters():
                p.normal_(std=0.1)
            other = sm.KVAttention(cfg, modalities).eval()
            other.load_state_dict(att.state_dict())
            for valid in (32, 29, 24):
                x = torch.randn(32, 96).bfloat16().chunk(4)[rank]
                ids = torch.randint(3, (32,))
                ids[valid:] = 2
                ctx = mag.ForwardContext(ids.chunk(4)[rank], valid)
                x = x[ctx.perm]
                angle = torch.randn(32, 4).chunk(4)[rank]
                rope = torch.cat([angle.sin(), angle.cos()], 1)
                with patch.object(mag, "flash_attn_func", small_flash):
                    baseline = att(x, rope, ctx)
                    gathered = other(x, rope, ctx)
                torch.testing.assert_close(gathered, baseline, atol=1e-5, rtol=0)
        if not rank:
            print("PASS 4-rank Gloo QKV all-to-all vs KV all-gather, mm and shared, valid 32/29/24")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(worker, args=(d + "/store",), nprocs=4, start_method="fork")
