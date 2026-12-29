"""Standard-library checks for the public package. No GPU or checkpoint required."""

import ast
import json
from pathlib import Path
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from magi2_gb10.quant import stage
from magi2_gb10.quant.manifest import PINS, sha

REPO = Path(__file__).resolve().parents[1]


class PortableChecks(unittest.TestCase):
    def test_internal_imports(self):
        # Validate all module paths and imported members without initializing CUDA.
        modules = {}
        files = [p for root in ("src", "scripts", "tests") for p in (REPO / root).rglob("*.py")]
        for path in files:
            if "src" not in path.relative_to(REPO).parts:
                continue
            parts = path.relative_to(REPO / "src").with_suffix("").parts
            name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            exports = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    exports.add(node.name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    exports.update(a.asname or a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.Assign):
                    exports.update(x.id for x in node.targets if isinstance(x, ast.Name))
            modules[name] = exports

        short = {name.split(".")[-1] for name in modules if "." in name}
        for path in files:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    name = node.module or ""
                    self.assertFalse(node.level, path)
                    self.assertNotIn(name, short, path)
                    if name.startswith("magi2_gb10"):
                        self.assertIn(name, modules, path)
                        for alias in node.names:
                            self.assertTrue(
                                alias.name in modules[name] or f"{name}.{alias.name}" in modules,
                                (path, name, alias.name),
                            )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, short, path)
                        if alias.name.startswith("magi2_gb10"):
                            self.assertIn(alias.name, modules, path)

    def test_pins(self):
        self.assertEqual(
            set(PINS), {stage.shard(i) for i in range(1, 41)} | {"base/audio_latent_stats.safetensors"}
        )
        for size, digest in PINS.values():
            self.assertGreater(size, 0)
            self.assertRegex(digest, "^[0-9a-f]{64}$")

    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "src"
            dst = Path(folder) / "dst"
            payload = bytes(range(256)) * 75
            src.write_bytes(payload)
            for prefix in (payload[:71], b"invalid", payload + b"extra"):
                dst.with_suffix(".part").write_bytes(prefix)
                for _ in range(2):
                    stage.copy(src, dst, sha(src))
                    self.assertEqual(dst.read_bytes(), payload)
                dst.unlink()
            dst.write_bytes(b"unrelated")
            with self.assertRaises(ValueError):
                stage.copy(src, dst)
            self.assertEqual(dst.read_bytes(), b"unrelated")
            self.assertEqual(src.read_bytes(), payload)

    def test_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture"
            data = {"t": {"shape": [2], "dtype": "BF16", "data_offsets": [0, 4]}}
            raw = json.dumps(data).encode()
            path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(4))
            self.assertEqual(stage.header(path), (data, len(raw) + 8))
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                stage.header(path)

    def test_rank_selection(self):
        with patch.object(stage, "seal", return_value={"files": {}}):
            for rank in range(4):
                names = [rel for _, rel, _ in stage.plan(rank)]
                self.assertEqual(len(names), 151)
                self.assertEqual(len(set(names)), 151)
                experts = [p.name for p in names if "_moe_nvfp4" in p.name]
                self.assertEqual(experts, [stage.expert(rank)] * 36)

    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as folder:
            for rank in range(4):
                for res in ("540p", "720p"):
                    for aspect in ("9:16", "16:9"):
                        cfg = REPO / f"configs/sample_{res}_i2av.example.json"
                        cmd = [
                            sys.executable,
                            str(REPO / "scripts/benchmark.py"),
                            "--dry-run",
                            "--config",
                            str(cfg),
                            "--aspect",
                            aspect,
                            "--run-id",
                            "test",
                        ]
                        env = dict(
                            os.environ, MAGI2_RANK=str(rank), MASTER_PORT="29742", MAGI2_RUN_DIR=folder
                        )
                        out = subprocess.check_output(cmd, env=env, text=True)
                        self.assertEqual(out.count("--resolution " + res), 2)
                        self.assertEqual(out.count("--aspect-ratio " + aspect), 2)
                        self.assertEqual(" decode " in out, rank == 0)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
