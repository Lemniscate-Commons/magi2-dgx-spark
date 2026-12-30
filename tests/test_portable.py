"""Standard-library checks for the public package. No GPU or checkpoint required."""

import ast
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from magi2_gb10.quant import stage
from magi2_gb10.quant.manifest import PINS, sha

REPO = Path(__file__).resolve().parents[1]


def _load_pure_functions(rel_path: str, names: set[str], extra_globals: dict | None = None) -> dict:
    """Extract pure top-level helper functions from a GPU module via AST without importing torch."""
    src = (REPO / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path)
    picked = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(picked) != len(names):
        raise AssertionError(f"Missing helpers in {rel_path}: {names - {n.name for n in picked}}")
    ns = dict(extra_globals or {})
    mod = ast.Module(body=picked, type_ignores=[])
    exec(compile(mod, rel_path, "exec"), ns)
    return ns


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

    def test_unified_dry_run(self):
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
            for res, default_sec in (("540p", 5.0), ("720p", 15.0)):
                cfg = REPO / f"configs/sample_{res}_i2av.example.json"
                cmd = [
                    sys.executable,
                    "-m",
                    "magi2_gb10.runtime.unified_resident",
                    "--config",
                    str(cfg),
                    "--run-dir",
                    str(Path(folder) / f"run_{res}"),
                    "--resolution",
                    res,
                    "--seconds",
                    str(default_sec),
                    "--dry-run",
                ]
                out = subprocess.check_output(cmd, env=env, text=True)
                data = json.loads(out)
                self.assertEqual(data["mode"], "unified_resident")
                self.assertEqual(data["resolution"], res)
                self.assertTrue(data["shard_dense"])
                self.assertEqual(data["split_dtype"], "bf16")
                self.assertEqual(data["cache_steps"], [6, 8, 10, 12])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_flat_shards_pure_math(self):
        ns = _load_pure_functions("src/magi2_gb10/runtime/flat_shards.py", {"align", "group_of"})
        align = ns["align"]
        group_of = ns["group_of"]

        self.assertEqual(align(0, 16), 0)
        self.assertEqual(align(1, 16), 16)
        self.assertEqual(align(64, 64), 64)
        self.assertEqual(align(65, 64), 128)

        self.assertEqual(group_of("pre_adapter.proj.weight"), "pre")
        self.assertEqual(group_of("post_adapter.out.weight"), "post")
        self.assertEqual(group_of("block.layers.0.attn.qkv.weight"), 0)
        self.assertEqual(group_of("block.layers.39.mlp.down.weight"), 39)
        self.assertIsNone(group_of("block.layers.2.moe_mlp.W_gate_up.weight"))
        self.assertIsNone(group_of("block.layers.2.moe_mlp.W_down.weight"))
        self.assertIsNone(group_of("block.layers.2.moe_mlp.router.weight"))
        with self.assertRaises(ValueError):
            group_of("unexpected.tensor.weight")
        with self.assertRaises(ValueError):
            group_of("block.layers.2.moe_mlp.unknown.weight")

    def test_sp4_strip_geometry(self):
        ns = _load_pure_functions(
            "src/magi2_gb10/runtime/stage_c_sp4_decode.py",
            {"compute_balanced_strips"},
            {"HALO_H1": 12},
        )
        strips_fn = ns["compute_balanced_strips"]

        # Verified 540p (H1=112) and 720p (H1=160) balanced strip geometries
        s540 = strips_fn(112, 4, 12)
        self.assertEqual([hi - lo for lo, hi, _, _ in s540], [34, 22, 22, 34])
        s720 = strips_fn(160, 4, 12)
        self.assertEqual([hi - lo for lo, hi, _, _ in s720], [46, 34, 34, 46])

        # General invariants across tiny, odd, and large spatial axes
        for total in (4, 5, 17, 27, 28, 63, 112, 160, 241):
            strips = strips_fn(total, 4, 12)
            self.assertEqual(len(strips), 4)
            self.assertEqual(strips[0][0], 0)
            self.assertEqual(strips[-1][1], total)
            for idx, (lo, hi, hlo, hhi) in enumerate(strips):
                self.assertLess(lo, hi)
                self.assertEqual(hlo, max(0, lo - 12))
                self.assertEqual(hhi, min(total, hi + 12))
                if idx > 0:
                    self.assertEqual(lo, strips[idx - 1][1])

        with self.assertRaises(ValueError):
            strips_fn(3, 4, 12)
        with self.assertRaises(ValueError):
            strips_fn(160, 2, 12)

    def test_generic_hygiene(self):
        pat = re.compile(
            r"(?:\b192\.168\.\d+\.\d+\b"
            r"|\b10\.\d+\.\d+\.\d+\b"
            r"|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"
            r"|[A-Za-z]:\\Users\\[^\\\s\"'`]+"
            r"|/home/[A-Za-z0-9._-]+"
            r"|/Users/[A-Za-z0-9._-]+"
            r"|Copyright\s+(?:\(c\)\s*)?\d{4}.*SandAI)",
            re.I,
        )
        hits = []
        for path in sorted(REPO.rglob("*")):
            if (
                not path.is_file()
                or ".git" in path.parts
                or "__pycache__" in path.parts
                or path.suffix == ".pyc"
            ):
                continue
            if path.name in {"ci.yml", "test_portable.py"}:
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for match in pat.finditer(txt):
                hits.append((str(path.relative_to(REPO)), match.group(0)))
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
