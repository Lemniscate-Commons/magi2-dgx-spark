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
