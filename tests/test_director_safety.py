"""Use spawn and a shared barrier to exercise symmetric step-boundary decisions."""
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


def _worker(rank, root, barrier, flags, result):
    from magi2_gb10.runtime.director import cancelled, headroom

    def gather(local):
        flags[rank] = local
        barrier.wait(10)
        row = list(flags[:])
        barrier.wait(10)
        return row

    mark = Path(root) / str(rank)
    cases = [cancelled(mark, gather)]
    if rank == 2:
        mark.touch()
    barrier.wait(10)
    cases.append(cancelled(mark, gather))
    if rank == 3:
        mark.mkdir()
    barrier.wait(10)
    try:
        cancelled(mark, gather)
    except ValueError:
        cases.append("invalid")
    cases.append(headroom(12*2**20, 26*2**20 - (rank == 1), gather))
    cases.append(headroom(12*2**20 - (rank == 0), 26*2**20, gather))
    cases.append(headroom(12*2**20, 26*2**20, gather))
    result.put(cases)


class Controller(unittest.TestCase):
    def test_four_rank_cancel_and_guards(self):
        from magi2_gb10.runtime.director import cancelled
        self.assertFalse(cancelled(None, None))
        with TemporaryDirectory() as root:
            ctx = get_context("spawn")
            barrier, flags, results = ctx.Barrier(4), ctx.Array("i", 4), ctx.Queue()
            jobs = [ctx.Process(target=_worker, args=(rank, root, barrier, flags, results)) for rank in range(4)]
            for proc in jobs:
                proc.start()
            try:
                for proc in jobs:
                    proc.join(20)
                    self.assertEqual(proc.exitcode, 0)
                for _ in jobs:
                    self.assertEqual(results.get(timeout=2), [False, True, "invalid", False, False, True])
            finally:
                for proc in jobs:
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(5)
                    proc.close()
                results.close()

    def test_negative_votes_and_shape(self):
        from magi2_gb10.runtime.director import headroom, thumbnail_shape, positions

        for peers in ([], [1], [1, 1, 1], [1, 1, 1, 1, 1]):
            with self.assertRaises(ValueError):
                headroom(1, 2, lambda _: peers)
        self.assertEqual(thumbnail_shape(80, 45), (32, 18))
        self.assertEqual(thumbnail_shape(56, 32), (32, 18))
        self.assertEqual(thumbnail_shape(45, 80), (18, 32))
        self.assertEqual(thumbnail_shape(18, 18), (18, 18))
        for n in (1, 17, 65, 189, 377):
            self.assertLessEqual(len(positions(n)), 10)
            self.assertEqual(positions(n), sorted(set(positions(n))))
            self.assertTrue(all(0 <= f < n for f in positions(n)))

    def test_proxy_does_not_mutate_inputs(self):
        from magi2_gb10.runtime.director import PreviewSequence

        class Box(list):
            def detach(self):
                return self

            def clone(self):
                return Box(self)

        class Source:
            V = 1

            def forward(self, *args, **kwargs):
                return Box([2]), Box([3])

        def observe(step, video, t, v):
            for data in (video, t, v):
                data[0] = 999

        src, x, ts, a = Source(), Box([7]), Box([9]), Box([8])
        proxy = PreviewSequence(src, lambda i: True, observe)
        v, s = proxy.forward(None, x, ts, a, 1.0)
        self.assertEqual([x, ts, a, v, s], [[7], [9], [8], [2], [3]])
        self.assertEqual(proxy.V, 1)

    def test_preview_opt_in(self):
        from magi2_gb10.runtime.unified_resident import parse_args
        cfg = ["--config", "input.json", "--run-dir", "output"]
        args = parse_args(cfg)
        self.assertIsNone(args.preview_vae)
        self.assertIsNone(args.cancel_file)
        for flags in (["--preview-steps", "1"], ["--preview-vae", "folder", "--preview-steps", "-1"],
                      ["--preview-vae", "folder", "--preview-steps", "16"],
                      ["--preview-vae", "folder", "--preview-steps", "2", "2"]):
            with self.assertRaises(SystemExit):
                parse_args(cfg + flags)
