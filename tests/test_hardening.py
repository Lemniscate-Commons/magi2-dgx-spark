"""CPU regressions for the resident safety and delivery contracts."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from magi2_gb10.runtime import unified_resident as resident

RT = Path(resident.__file__).parent
ROOT = RT.parents[2]


class RuntimeTests(unittest.TestCase):
    def test_optimized_guards(self):
        for path in [*RT.glob("*.py"), *(ROOT / "tests").glob("*.py")]:
            tree = ast.parse(path.read_text("utf-8"))
            self.assertFalse(any(isinstance(n, ast.Assert) for n in ast.walk(tree)), path)

    def test_policy(self):
        for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
            with self.assertRaises(ValueError):
                resident.read_policy({key: "max_split_size_mb:32, expandable_segments:True"})
        for key, bad in (("MAGI_FUSE_QK", "yes"), ("MAGI_IO_THREADS", "3"), ("MAGI_IO_DIRECT", "2")):
            with self.assertRaises(ValueError):
                resident.read_policy({key: bad})
        self.assertEqual(resident.read_policy({}).io_threads, 4)

    def test_recipe(self):
        from magi2_gb10.runtime.job_spec import validate_recipe
        validate_recipe(("irow", "irow", "i64", "i64"))
        for bad in (("irow", "i64", "i64", "i64"), ("irow", "irow", "i64", "irow")):
            with self.assertRaises(ValueError):
                validate_recipe(bad)

    def test_transport(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nccl.log"
            path.write_text("via NET/Socket")
            with self.assertRaises(RuntimeError):
                resident.transport(path)
            path.write_text("via NET/IB\n" * 136)
            self.assertEqual(resident.transport(path)["ib_channels"], 136)

    def test_trace_preserves_primary(self):
        run = object.__new__(resident.ResidentRun)
        def fail():
            raise OSError("first error")
        def broken():
            raise ValueError("telemetry error")
        run.dist = SimpleNamespace(barrier=lambda: None)
        run.trace = SimpleNamespace(begin=lambda name: None, end=broken, data={}, job={}, flush=broken)
        run.verify = lambda ok, label: None
        with self.assertRaisesRegex(OSError, "first error"):
            run._phase("stage_c", fail)

    def test_launcher(self):
        scripts = ROOT / "scripts"
        self.assertNotIn("$PWD/nccl", (scripts / "run_node.sh").read_text())
        self.assertIn('"unified"', (scripts / "measure_run.py").read_text())

class BindingTests(unittest.TestCase):
    def test_same_layout_wrong_bytes(self):
        from magi2_gb10.runtime.provenance import verify_files
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rank0.safetensors"
            p.write_bytes(b"ABCD")
            files = {p.name: sha256(b"ABCD").hexdigest()}
            verify_files(Path(tmp), files, {p.name})
            p.write_bytes(b"ABCE")
            with self.assertRaises(ValueError):
                verify_files(Path(tmp), files, {p.name})
            with self.assertRaises(ValueError):
                verify_files(Path(tmp), {}, {p.name})

    def test_frozen_frame(self):
        from magi2_gb10.runtime.provenance import freeze_frame
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "anchor.png"
            path.write_bytes(b"original RGB")
            with freeze_frame(path, lambda p: Path(p).read_bytes()) as (copy, anchor, digest):
                path.write_bytes(b"other RGB")
                self.assertEqual(Path(copy).read_bytes(), anchor)
            self.assertEqual(anchor, b"original RGB")
            self.assertEqual(len(digest), 64)

    def test_uma_truth_table(self):
        from magi2_gb10.runtime.job_spec import lockstep_cleanup_reason as check
        import itertools
        for bits in itertools.product((False, True), repeat=8):
            ranks = [(int(8-low) << 20, int(2+high) << 30) for low, high in zip(bits[:4], bits[4:])]
            self.assertEqual(bool(check(3, 16, 9 << 20, ranks)), any(a and b for a, b in zip(bits, bits[4:])))
            self.assertEqual(check(3, 16, 1, ranks), "low_uma")
            self.assertEqual(check(2, 16, 1, ranks), "phase")

    def test_duration_and_identity(self):
        from magi2_gb10.runtime.job_spec import _spec, _validate_args
        a = resident.parse_args(["--config", "req.json", "--run-dir", "runs"])
        def spec(**kw):
            return _spec(a, dict(prompt="test", fps=25, seconds=2, **kw), Path("req.json"))
        with self.assertRaises(ValueError):
            spec(frames=375)
        with self.assertRaises(ValueError):
            _validate_args(a, spec(width=4096, height=4096))
        data = resident._summary(a, None, spec(), Path("."))
        a.loudnorm = not a.loudnorm
        after = resident._summary(a, None, spec(), Path("."))
        self.assertEqual(data["generation_sha256"], after["generation_sha256"])
        for k in ("delivery_sha256", "execution_policy_sha256"):
            self.assertNotEqual(data[k], after[k])
        self.assertEqual(resident._compute_tail_dup(25, 49, 1.97, False, None), 1)

    def test_memory_and_cache(self):
        self.assertNotIn("quant_46/layer_02", (RT / "stream_load.py").read_text())
        with self.assertRaises(ValueError):
            resident.host_growth({"pinned_bytes": 1, "process_VmRSS": 100}, (0, 100))

    def test_exact_steps_are_dense_sage_exclusions(self):
        from magi2_gb10.runtime.mask_layout import SparseConfig
        cfg = SparseConfig(enabled=True, backend="sage", sparse_backend="a", dense_steps=(3,), exact_steps=(3,))
        self.assertEqual(cfg.route(3, 12, False), "dense_bf16")
        self.assertEqual(cfg.route(3, 12, True), "sparse_a")
        self.assertEqual(SparseConfig(enabled=True, backend="sage", dense_steps=(3,), exact_steps=()).route(3, 12, False), "dense_sage")
