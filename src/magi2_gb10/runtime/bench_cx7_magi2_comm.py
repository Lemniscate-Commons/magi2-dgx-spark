"""NCCL transport evidence, 6 bidirectional pairs and actual MAGI collective layouts."""

import argparse
import itertools
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from inference.infra import parallel


def counters():
    paths = Path("/sys/class/infiniband").glob("*/ports/*/counters/port_*_data")
    return {str(p): int(p.read_text()) * 4 for p in paths if p.name in ("port_xmit_data", "port_rcv_data")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=115676)
    ap.add_argument("--repeat", type=int, default=8)
    a = ap.parse_args()
    from magi2_gb10.runtime import cx7_ring

    cx7_ring.install(parallel)
    dev = parallel.init_distributed()
    try:
        r = dist.get_rank()
        if dist.get_world_size() != 4 or a.seq % 4:
            raise ValueError("4 ranks, padded S required")
        result = {}
        print("NCCL", torch.cuda.nccl.version(), flush=True)
        # Initialize NCCL collectively before the first subset batch_isend_irecv.
        dist.barrier()

        def measure(name, fn, nbytes):
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            dist.barrier()
            start = counters()
            times = []
            for _ in range(a.repeat):
                dist.barrier()
                torch.cuda.synchronize()
                t = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                dt = torch.tensor(time.perf_counter() - t, device=dev, dtype=torch.float64)
                dist.all_reduce(dt, op=dist.ReduceOp.MAX)
                times.append(dt.item())
            stop = counters()
            med = statistics.median(times)
            result[name] = dict(
                median_s=med,
                p95_s=sorted(times)[math.ceil(0.95 * a.repeat) - 1],
                sent_bytes_per_active_rank=nbytes,
                GB_s=nbytes / med / 1e9,
                rdma_byte_delta={p: stop[p] - start[p] for p in start},
            )
            if not r:
                print(name, result[name], flush=True)

        x = torch.full((32 * 1024**2,), r + 1, dtype=torch.bfloat16, device=dev)
        y = torch.empty_like(x)
        tmp = torch.empty_like(x)
        for i, j in itertools.combinations(range(4), 2):

            def pair():
                cx7_ring.pair(r, i, j, x, y, tmp)

            measure(f"pair_{i}_{j}", pair, x.nbytes)
            if r in (i, j) and y[0].item() != i + j - r + 1:
                raise ValueError("P2P payload")

        probe = torch.arange(4 * 128 * 16, device=dev).reshape(128, 4, 16) + r * 100000
        heads = parallel.seq_to_head(probe)
        for src, part in enumerate(heads.chunk(4)):
            if not (torch.equal(part, probe[:, r : r + 1] + (src - r) * 100000)):
                raise ValueError('bench_cx7_magi2_comm: torch.equal(part, probe[:, r : r + 1] + (src - r) * 100000)')
        if not (torch.equal(parallel.head_to_seq(heads), probe)):
            raise ValueError('bench_cx7_magi2_comm: torch.equal(parallel.head_to_seq(heads), probe)')

        from types import SimpleNamespace
        from magi2_gb10.runtime import sm121_magi2_modules as sm

        torch.manual_seed(121)
        with torch.no_grad():
            cfg = SimpleNamespace(hidden_size=256, head_dim=128, num_heads_q=64, num_heads_kv=8)
            att = sm.mag.Attention(cfg, 3).eval().to(dev)
            for param in att.parameters():
                param.normal_(std=0.06)
            other = sm.KVAttention(cfg, 3).eval().to(dev)
            other.load_state_dict(att.state_dict())
            x = torch.randn(1024, 256, device=dev, dtype=torch.bfloat16).chunk(4)[r]
            ctx = sm.mag.ForwardContext(torch.randint(3, (1024,), device=dev).chunk(4)[r], 1021)
            x = x[ctx.perm]
            angle = torch.randn(1024, 48, device=dev).chunk(4)[r]
            rope = torch.cat([angle.sin(), angle.cos()], 1)
            baseline = att(x, rope, ctx)
            gathered = other(x, rope, ctx)
            if not torch.isfinite(baseline).all() or not torch.isfinite(gathered).all():
                raise ValueError("non-finite attention")
            close = torch.isclose(gathered, baseline, atol=1e-4, rtol=0.001)
            result["kv_parity"] = {
                "mismatched": int((~close).sum()),
                "max_abs": (gathered - baseline).abs().max().item(),
                "valid": 1021,
            }

        def buf(h):
            return torch.ones(a.seq // 4, h, 128, device=dev, dtype=torch.bfloat16)

        q, k, v = buf(64), buf(8), buf(8)

        def ulysses():
            qt, kt, vt = map(parallel.seq_to_head, (q, k, v))
            return parallel.head_to_seq(qt)

        measure("all_to_all_QKV_and_return", ulysses, 6912 * a.seq)
        kv = torch.stack((k, v), 1)
        measure("all_gather_KV", lambda: parallel.gather_rows(kv), 3072 * a.seq)
        moe = buf(64).view(a.seq // 4, 16, 512)
        measure("moe_roundtrip", lambda: parallel.head_to_seq(parallel.seq_to_head(moe)), 6144 * a.seq)
        Path(f"cx7-rank{r}.json").write_text(json.dumps(result, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
