"""Portable F10 checks. The timing object is a deterministic stand-in for CUDA events."""
import types
import unittest
from unittest.mock import patch


class Event:
    ticks = 0

    def __init__(self, **kw):
        self.t = 0

    def record(self):
        Event.ticks += 1
        self.t = Event.ticks

    def elapsed_time(self, other):
        return other.t - self.t


class TestSpans(unittest.TestCase):
    def test_int8_and_w4_are_counted_and_restored(self):
        from magi2_gb10.runtime.step_profile import StepProfile

        spy = types.SimpleNamespace()
        spy.i8 = spy.w4 = lambda x: x
        original = spy.i8
        p = StepProfile.empty(Event)
        try:
            p.wrap(spy, "w4", "routed_w4")
            p.wrap(spy, "i8", "routed_i8")
            self.assertIs(spy.i8(spy), spy)
            spy.w4(1)
            row = p.report()
            self.assertEqual(row["routed_ms"], 2)
            self.assertEqual(row["routed_i8_calls"], 1)
            self.assertEqual(row["routed_w4_calls"], 1)
            self.assertEqual(row["routed_i8_ms"], 1)
            self.assertEqual(p.report()["routed_ms"], 0)
        finally:
            p.close()
        self.assertIs(spy.i8, original)
        self.assertIs(spy.w4, original)

    def test_launch_proxy_and_restore_on_error(self):
        from magi2_gb10.runtime.step_profile import StepProfile

        p = StepProfile.empty(Event)
        kernel = {0: lambda: 3}
        mod = types.SimpleNamespace(kernel=kernel, fail=lambda: 1 / 0)
        try:
            p.wrap_kernel(mod, "kernel", "main")
            p.wrap(mod, "fail", "restore")
            self.assertEqual(mod.kernel[0](), 3)
            with self.assertRaises(ZeroDivisionError):
                mod.fail()
            row = p.report()
            self.assertEqual(row["main_ms"], 1)
            self.assertEqual(row["restore_ms"], 1)
            self.assertEqual(row["selector_ms"], 0)
            self.assertEqual(row["pack_ms"], 0)
            self.assertEqual(p.scope, "other")
        finally:
            p.close()
        self.assertIs(mod.kernel, kernel)

    def test_real_entry_points_are_registered(self):
        from magi2_gb10.runtime.step_profile import StepProfile
        import magi2_gb10.runtime as runtime

        class Fake:
            def __getattr__(self, key):
                return lambda *args, **kw: True

        net = types.SimpleNamespace(block=types.SimpleNamespace(layers=[]))
        modules = {k: Fake() for k in ("p0_kernels", "p0_route_fused", "int8_moe", "sparse_attn_sm121", "local_q", "path_a")}
        with patch.dict(runtime.__dict__, modules):
            p = StepProfile(net, Fake(), None, event_factory=Event)
            try:
                modules["int8_moe"].fused()
                modules["p0_route_fused"].routing()
                modules["sparse_attn_sm121"]._select_blocks()
                modules["path_a"].pack()
                modules["path_a"].dense_attention_with_sinks()
                row = p.report()
                for key in ("selector", "pack", "restore", "routed_i8", "routed_w4"):
                    self.assertEqual(row[key + "_calls"], 1)
            finally:
                p.close()
