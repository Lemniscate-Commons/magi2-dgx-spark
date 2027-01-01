"""Exercise real policy consensus and local error votes with four processes."""
from datetime import timedelta
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist

from magi2_gb10.runtime import unified_resident as runtime


def worker(rank, url=None):
    gpu = url is None
    if gpu:
        torch.cuda.set_device(0)
    dist.init_process_group("nccl" if gpu else "gloo", init_method=url, rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    try:
        run = object.__new__(runtime.ResidentRun)
        run.rank, run.dist, run.torch = rank, dist, torch
        run.device = torch.device("cuda:0" if gpu else "cpu")
        run.args = SimpleNamespace(expected_latents=None)
        os.environ["MAGI_FUSE_QK"] = "0" if rank == 1 else "1"

        def expect(label, fn):
            try:
                fn()
            except RuntimeError as exc:
                if label not in str(exc):
                    raise
                print("CONVERGED", rank, label, flush=True)
            else:
                raise AssertionError(label)
            dist.barrier()

        expect("policy differs", lambda: run.check_queue([]))

        def fail():
            raise ValueError("injected assembly failure")

        def assemble():
            with runtime.checked_local(torch, dist, run.device, "Stage C strip assembly failed"):
                if rank == 0:
                    fail()

        expect("Stage C", assemble)
        expect("Stage C", lambda: run.primary(fail, "Stage C finalize failed"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.json"
            if rank == 2:
                path.mkdir()
            expect("Receipt write failed", lambda: run.save(path, {}))
            run.save(path.with_name("control.json"), {"rank": rank})
        def broken_close():
            if rank == 2:
                raise OSError("injected trace failure")

        def stop():
            raise runtime.Cancelled(1)

        run.trace = SimpleNamespace(data={}, job={}, begin=lambda name: None, end=broken_close, flush=lambda: None)
        expect("Cancellation cleanup", lambda: run._phase("stage_b", stop))
        run.trace.end, run.trace.flush = run.trace.flush, broken_close
        expect("Cancellation cleanup", lambda: run._phase("stage_b", stop))
        print("CONTROL PASS", rank, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "RANK" in os.environ:
        worker(int(os.environ["RANK"]))
    else:
        with tempfile.TemporaryDirectory() as temp:
            torch.multiprocessing.spawn(worker, args=((Path(temp) / "store").as_uri(),), nprocs=4)
