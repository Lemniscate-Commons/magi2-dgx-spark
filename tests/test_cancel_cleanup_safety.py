"""No third-party dependencies. Simulate local and remote failure votes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from magi2_gb10.runtime import director as ctrl, unified_resident as runtime


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))
        self.run = run = object.__new__(runtime.ResidentRun)
        run.args = NS(jobs="queue.json", cancel_file=str(self.path / "stop"), profile="v1.4",
                      solver="unipc2", preset="draft", steps=10, comparable_group="draft-u10",
                      preview_vae="assets", preview_jobs=None, preview_steps=[5])
        run.root = self.path
        run.rank, run.inventory = 0, None
        run.trace = NS(data={}, job={}, begin=Mock(), end=Mock(), flush=Mock())
        run.d = NS(usage=lambda: (32*2**20, 0), versions={}, Trace=lambda *args, **kw: run.trace)
        run.dist = NS(barrier=Mock(), broadcast_object_list=Mock())
        run.events = []
        run.torch = NS(cuda=NS(memory_reserved=lambda: 5, empty_cache=Mock()))
        run._collect = Mock()
        run.verify = self.verify
        run._gather_control = lambda v: [v]*4

    @staticmethod
    def verify(ok, error):
        if not ok:
            raise RuntimeError(error)

    def test_failing_end_or_flush_is_fatal(self):
        for where in ("end", "flush"):
            with self.subTest(where=where):
                self.run.trace.end, self.run.trace.flush = Mock(), Mock()
                getattr(self.run.trace, where).side_effect = OSError("No space")
                with self.assertRaisesRegex(RuntimeError, "Cancellation cleanup"):
                    self.run._phase("stage_b", Mock(side_effect=ctrl.Cancelled(3)))

    def test_cancel_before_encode(self):
        Path(self.run.args.cancel_file).touch()
        self.run._cancelled = Mock(return_value="cancelled")
        self.run.encode = Mock(side_effect=AssertionError("Stage A started"))
        self.assertEqual(self.run.generate("item", dict(image=None, reference_groups=[]), None), "cancelled")
        self.run.encode.assert_not_called()
        self.run._cancelled.assert_called_once_with("item", self.path/"item", 0)
        self.assertFalse((self.path/"item/stage_a.json").exists())

    def test_release_preview_and_recoverable_error(self):
        run = self.run
        run._memfree_kib = lambda _: 15*2**20
        for response in [dict(state="thumbnail"), RuntimeError("decoder")]:
            with self.subTest(response=response):
                control = run._director(None, self.path)
                self.assertTrue(control.selected(5))
                run.torch.cuda.empty_cache.reset_mock()
                fn = Mock(side_effect=response) if isinstance(response, Exception) else lambda: response
                control.execute(fn)
                run.torch.cuda.empty_cache.assert_called_once_with()
                self.assertEqual(run.events[-1]["reason"], "director")
                self.assertEqual(run.events[-1]["point"], "preview")

    def test_aspect_and_edges(self):
        for shape, expected in [((48, 48), (24, 24)), ((64, 48), (32, 24)), ((48, 64), (24, 32)),
                                ((16, 12), (16, 12)), ((80, 45), (32, 18)), ((32, 56), (18, 32))]:
            self.assertEqual(ctrl.thumbnail_shape(*shape), expected)

    def test_advice_on_both_assets(self):
        files = ("config.json", "model.safetensors")
        for name in files:
            (self.path/name).touch()
        with patch.object(ctrl.os, "posix_fadvise", create=True) as drop, \
                patch.object(ctrl.os, "POSIX_FADV_DONTNEED", 4, create=True):
            ctrl.drop_decoder_pages(self.path)
            self.assertEqual(drop.call_count, len(files))
