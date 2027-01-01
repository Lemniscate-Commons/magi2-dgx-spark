"""Standard-library checks for the public package. No GPU or checkpoint required."""

import ast
from contextlib import nullcontext
import builtins
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from magi2_gb10.quant import stage
from magi2_gb10.quant.manifest import PINS, sha
from magi2_gb10.runtime import unified_resident
from magi2_gb10.runtime.mask_layout import MaskLayout, SparseConfig

REPO = Path(__file__).resolve().parents[1]
BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__package__", "__doc__", "__spec__"}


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


def _collect_undefined_names(path: Path) -> list[tuple[int, str]]:
    """Static lexical-scope check catching undefined globals (e.g., stray lab constants)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    has_future_ann = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    missing: list[tuple[int, str]] = []

    def bind_target(node: ast.AST, scope: set[str]) -> None:
        if isinstance(node, ast.Name):
            scope.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                bind_target(elt, scope)
        elif isinstance(node, ast.Starred):
            bind_target(node.value, scope)

    def collect_scope_defs(stmts: list[ast.stmt], scope: set[str]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope.add(st.name)
            elif isinstance(st, (ast.Import, ast.ImportFrom)):
                for a in st.names:
                    scope.add(a.asname or a.name.split(".")[0])
            elif isinstance(st, ast.Assign):
                for t in st.targets:
                    bind_target(t, scope)
            elif isinstance(st, ast.AnnAssign):
                bind_target(st.target, scope)
            elif isinstance(st, ast.AugAssign):
                bind_target(st.target, scope)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                bind_target(st.target, scope)
                collect_scope_defs(st.body + st.orelse, scope)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    if item.optional_vars is not None:
                        bind_target(item.optional_vars, scope)
                collect_scope_defs(st.body, scope)
            elif isinstance(st, ast.If):
                collect_scope_defs(st.body + st.orelse, scope)
            elif isinstance(st, ast.While):
                collect_scope_defs(st.body + st.orelse, scope)
            elif isinstance(st, ast.Try):
                collect_scope_defs(st.body + st.orelse + st.finalbody, scope)
                for h in st.handlers:
                    if h.name:
                        scope.add(h.name)
                    collect_scope_defs(h.body, scope)
            elif isinstance(st, ast.Global):
                scope.update(st.names)
            elif isinstance(st, ast.Nonlocal):
                scope.update(st.names)
            else:
                for sub in ast.walk(st):
                    if isinstance(sub, ast.NamedExpr):
                        bind_target(sub.target, scope)

    def walk_expr(node: ast.AST | None, scopes: list[set[str]]) -> None:
        if node is None:
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                if node.id not in BUILTINS and not any(node.id in s for s in scopes):
                    missing.append((node.lineno, node.id))
            return
        if isinstance(node, ast.Lambda):
            lscope: set[str] = set()
            args = node.args
            for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                lscope.add(a.arg)
            if args.vararg:
                lscope.add(args.vararg.arg)
            if args.kwarg:
                lscope.add(args.kwarg.arg)
            for d in (*args.defaults, *args.kw_defaults):
                walk_expr(d, scopes)
            walk_expr(node.body, scopes + [lscope])
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            cscope: set[str] = set()
            cur = scopes + [cscope]
            for idx, gen in enumerate(node.generators):
                walk_expr(gen.iter, scopes if idx == 0 else cur)
                bind_target(gen.target, cscope)
                for cond in gen.ifs:
                    walk_expr(cond, cur)
            if isinstance(node, ast.DictComp):
                walk_expr(node.key, cur)
                walk_expr(node.value, cur)
            else:
                walk_expr(node.elt, cur)
            return
        if isinstance(node, ast.NamedExpr):
            walk_expr(node.value, scopes)
            bind_target(node.target, scopes[-1])
            return
        for child in ast.iter_child_nodes(node):
            walk_expr(child, scopes)

    def walk_stmts(stmts: list[ast.stmt], scopes: list[set[str]]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in st.decorator_list:
                    walk_expr(dec, scopes)
                for d in (*st.args.defaults, *st.args.kw_defaults):
                    walk_expr(d, scopes)
                if not has_future_ann:
                    for a in (*st.args.posonlyargs, *st.args.args, *st.args.kwonlyargs):
                        walk_expr(a.annotation, scopes)
                    if st.args.vararg:
                        walk_expr(st.args.vararg.annotation, scopes)
                    if st.args.kwarg:
                        walk_expr(st.args.kwarg.annotation, scopes)
                    walk_expr(st.returns, scopes)
                fscope: set[str] = set()
                for a in (*st.args.posonlyargs, *st.args.args, *st.args.kwonlyargs):
                    fscope.add(a.arg)
                if st.args.vararg:
                    fscope.add(st.args.vararg.arg)
                if st.args.kwarg:
                    fscope.add(st.args.kwarg.arg)
                collect_scope_defs(st.body, fscope)
                walk_stmts(st.body, scopes + [fscope])
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    walk_expr(dec, scopes)
                for base in st.bases:
                    walk_expr(base, scopes)
                for kw in st.keywords:
                    walk_expr(kw.value, scopes)
                cscope: set[str] = set()
                collect_scope_defs(st.body, cscope)
                walk_stmts(st.body, scopes + [cscope])
            elif isinstance(
                st, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)
            ):
                continue
            elif isinstance(st, ast.AnnAssign):
                if not has_future_ann:
                    walk_expr(st.annotation, scopes)
                walk_expr(st.value, scopes)
            elif isinstance(st, ast.If):
                walk_expr(st.test, scopes)
                walk_stmts(st.body, scopes)
                walk_stmts(st.orelse, scopes)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                walk_expr(st.iter, scopes)
                walk_stmts(st.body, scopes)
                walk_stmts(st.orelse, scopes)
            elif isinstance(st, ast.While):
                walk_expr(st.test, scopes)
                walk_stmts(st.body, scopes)
                walk_stmts(st.orelse, scopes)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    walk_expr(item.context_expr, scopes)
                walk_stmts(st.body, scopes)
            elif isinstance(st, ast.Try):
                walk_stmts(st.body, scopes)
                for h in st.handlers:
                    walk_expr(h.type, scopes)
                    walk_stmts(h.body, scopes)
                walk_stmts(st.orelse, scopes)
                walk_stmts(st.finalbody, scopes)
            else:
                for child in ast.iter_child_nodes(st):
                    walk_expr(child, scopes)

    top_scope: set[str] = set()
    collect_scope_defs(tree.body, top_scope)
    walk_stmts(tree.body, [top_scope])
    return missing


class PortableChecks(unittest.TestCase):
    def test_internal_imports(self):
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

    def test_no_undefined_globals(self):
        files = sorted(p for root in ("src", "scripts", "tests") for p in (REPO / root).rglob("*.py"))
        bad = {}
        for path in files:
            hits = _collect_undefined_names(path)
            if hits:
                bad[str(path.relative_to(REPO))] = hits
        self.assertEqual(bad, {})

    def test_pins(self):
        sources = {stage.shard(i) for i in range(1, 42)}
        sources.update({"base/audio_latent_stats.safetensors", "base/model.safetensors.index.json",
                        "base/config.json", "vae/Wan2.2_VAE.pth", "ear_vae/pretrained_weight/ear_vae_44k.pyt",
                        "turbo_vae/config.json", "turbo_vae/model.safetensors"})
        encoder = {f"model.safetensors-{i:05d}-of-00011.safetensors" for i in range(1, 12)}
        encoder.update({"config.json", "chat_template.jinja", "generation_config.json", "merges.txt",
                        "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                        "preprocessor_config.json", "video_preprocessor_config.json", "vocab.json"})
        self.assertEqual(set(PINS), sources | {"text_encoder/"+n for n in encoder})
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
                self.assertEqual(len(names), 115)
                self.assertEqual(len(set(names)), 115)
                audits = [p for _, p, _ in stage.sidecars(rank) if p.name == "manifest.json"]
                self.assertEqual(len(set(audits)), 36)
                experts = [p.name for p in names if "_moe_nvfp4" in p.name]
                self.assertEqual(experts, [stage.expert(rank)] * 36)

    def test_stage_media_all_ranks(self):
        # SP-4 decoding requires Wan2.2_VAE.pth on all 4 ranks; EAR-VAE and audio stats stay rank-0-only.
        for rank in range(4):
            items = [dst.relative_to(stage.MODEL).as_posix() for _, dst, _ in stage.media(rank)]
            self.assertIn("vae/Wan2.2_VAE.pth", items)
            if rank == 0:
                self.assertIn("base/audio_latent_stats.safetensors", items)
                self.assertIn("ear_vae/pretrained_weight/ear_vae_44k.pyt", items)
            else:
                self.assertEqual(items, ["vae/Wan2.2_VAE.pth"])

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

    def test_unified_dry_run_and_import_order(self):
        # Verify sm121_magi2_modules is imported before flow or inference.* in _load_runtime_deps.
        tree = ast.parse((REPO / "src/magi2_gb10/runtime/unified_resident.py").read_text(encoding="utf-8"))
        loader_fn = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_load_runtime_deps"
        )
        sm_line = flow_line = inf_line = None
        for node in ast.walk(loader_fn):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = {a.name for a in node.names}
                if mod == "magi2_gb10.runtime" and "sm121_magi2_modules" in names:
                    sm_line = node.lineno
                if mod == "magi2_gb10.runtime" and "flow" in names:
                    flow_line = node.lineno
                if mod.startswith("inference.") and inf_line is None:
                    inf_line = node.lineno
        self.assertIsNotNone(sm_line)
        self.assertLess(sm_line, flow_line)
        self.assertLess(sm_line, inf_line)

        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
            for res, aspect in (("540p", "9:16"), ("720p", "16:9")):
                cfg = REPO / f"configs/sample_{res}_i2av.example.json"
                cmd = [
                    sys.executable,
                    "-m",
                    "magi2_gb10.runtime.unified_resident",
                    "--config",
                    str(cfg),
                    "--aspect",
                    aspect,
                    "--run-dir",
                    str(Path(folder) / f"run_{res}"),
                    "--dry-run",
                ]
                out = subprocess.check_output(cmd, env=env, text=True)
                data = json.loads(out)
                self.assertEqual(data["mode"], "unified_resident")
                self.assertEqual(data["resolution"], res)
                self.assertEqual(data["aspect"], aspect)
                self.assertEqual(data["seconds"], 2.0)
                self.assertEqual(data["fps"], 12.5)
                self.assertTrue(
                    data["image"].endswith(
                        "waterfall-portrait.png" if aspect == "9:16" else "waterfall-wide.png"
                    )
                )
                self.assertTrue(data["shard_dense"])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_unified_mocked_orchestration(self):
        """Pure-stdlib CPU integration test exercising all six P0 wiring invariants."""

        class FakeArray:
            def __init__(self, shape, data=None):
                self.shape = tuple(shape)
                self.ndim = len(self.shape)
                self._data = data if data is not None else bytes(max(1, shape[0]))

            def __len__(self):
                return self.shape[0]

            def __getitem__(self, sl):
                if isinstance(sl, slice):
                    stop = self.shape[0] if sl.stop is None else min(sl.stop, self.shape[0])
                    start = 0 if sl.start is None else sl.start
                    return FakeArray((max(0, stop - start), *self.shape[1:]), self._data)
                if isinstance(sl, int):
                    return FakeArray(self.shape[1:], self._data)
                return FakeArray(self.shape, self._data)

            def __setitem__(self, _idx, _val):
                if _idx == 0:
                    self._data = _val.tobytes()

            def astype(self, _dtype):
                return self

            def __sub__(self, _other):
                return self

            def mean(self):
                return 0.0

            def tobytes(self):
                return self._data

            def all(self):
                return True

        class FakeTensor:
            def __init__(self, val=0, shape=(1, 1), ptr=100, nbytes=16):
                self.val = val
                self.shape = tuple(shape)
                self._ptr = ptr
                self.nbytes = nbytes

            def __and__(self, other):
                return self

            def __le__(self, other):
                return self

            def max(self):
                return 1.0

            def item(self):
                return self.val

            def tolist(self):
                return list(self.val) if isinstance(self.val, (list, tuple)) else [self.val]

            def to(self, *_a, **_kw):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def contiguous(self):
                return self

            def view(self, *_a):
                return self

            def numpy(self):
                return FakeArray(self.shape, b"latent-bytes")

            def all(self):
                return FakeTensor(1)

            def data_ptr(self):
                return self._ptr

            def __getitem__(self, sl):
                if isinstance(sl, tuple) and len(sl) == 2 and isinstance(sl[1], slice):
                    return FakeTensor(self.val, (self.shape[0], 1, *self.shape[2:]))
                return self

        class FakeNP:
            @staticmethod
            def array_equal(a, b):
                return a.shape == b.shape and a.tobytes() == b.tobytes()

            int16 = int

            @staticmethod
            def isfinite(_x):
                return FakeArray((1,))

            @staticmethod
            def pad(arr, pad_width):
                add = pad_width[0][1]
                return FakeArray((arr.shape[0] + add, arr.shape[1]), arr._data)

            @staticmethod
            def asarray(_x):
                return FakeArray((896, 512, 3), b"anchor")

            @staticmethod
            def abs(x):
                return x

            @staticmethod
            def save(path, _arr):
                Path(path).write_bytes(b"npy")

        class FakeTorch:
            no_grad = staticmethod(nullcontext)
            stack = staticmethod(lambda tensors: FakeTensor(1))
            int32 = "int32"
            int64 = "int64"
            uint8 = "uint8"

            class cuda:
                @staticmethod
                def memory_allocated():
                    return 1024

                @staticmethod
                def memory_reserved():
                    return 2048

                @staticmethod
                def set_device(_d):
                    pass

                @staticmethod
                def synchronize():
                    pass

                @staticmethod
                def empty_cache():
                    observed["cleanup"] += 1

            class backends:
                class cuda:
                    class matmul:
                        allow_tf32 = True

            @staticmethod
            def device(name):
                return name

            @staticmethod
            def tensor(val, **_kw):
                return FakeTensor(val)

            @staticmethod
            def save(_obj, path):
                Path(path).write_bytes(b"pt")

            @staticmethod
            def isfinite(_t):
                return FakeTensor(1)

            @staticmethod
            def equal(_a, _b):
                return True

        class FakeDist:
            class ReduceOp:
                MAX = "max"
                MIN = "min"

            def __init__(self):
                self.inited = False

            def is_initialized(self):
                return self.inited

            def init_process_group(self, **_kw):
                self.inited = True

            def destroy_process_group(self):
                self.inited = False

            def barrier(self):
                pass

            def all_reduce(self, _t, **_kw):
                pass

            def all_gather_object(self, dst, obj):
                for i in range(len(dst)):
                    dst[i] = obj

            def broadcast_object_list(self, _lst, src=0):
                pass

        class FakeEP:
            def __init__(self):
                self.step = -1

        class FakeBook:
            def __init__(self):
                self.timing_calls = []

            def owned(self, _net):
                return [FakeTensor(ptr=1234, nbytes=64)]

            def timings(self, skipped=False):
                self.timing_calls.append(skipped)
                return {"weight_gather_ms": 12.0}

        class FakeNet:
            def __init__(self):
                self._shard_book = FakeBook()
                self._eps = [FakeEP() for _ in range(36)]
                self.forward = lambda *_a, **_kw: (_ for _ in ()).throw(
                    AssertionError("default forward called")
                )

            def modules(self):
                return self._eps

            def __call__(self, *a, **kw):
                return self.forward(*a, **kw)

        observed = {
            "load_kwargs": None,
            "steps": [],
            "mux_audio_shape": None,
            "advise": False,
            "cleanup": 0,
            "loads": 0,
            "anchors": [],
            "mixed_flags": [],
            "ep_config": None,
        }

        def fake_transformer_forward(self, *_a, **_kw):
            p = self._sparse_plan
            observed["ep_config"] = (
                getattr(self._eps[0], "moe_precision", None),
                getattr(self._eps[0], "total_steps", None),
            )
            for layer in range(40):
                kind = p.cfg.route(p.step, layer, p.is_sparse_step())
                p.calls.append((layer, kind))
                if kind == "sparse_c1":
                    p.bounded_calls.append((True, 36.0))
                if kind == "sparse_a":
                    p.device_bounds.append(FakeTensor())
            observed["steps"].append(
                (self._sparse_plan.step, None if self._magcache is None else self._magcache.step, self._eps[0].step)
            )
            return FakeTensor(1)

        class FakeSM:
            EP = FakeEP
            MX = type("MX", (), {})
            mag = object()
            p0 = SimpleNamespace(transformer_forward=fake_transformer_forward)

            @staticmethod
            def load_config(_p):
                return SimpleNamespace(evaluation_config=SimpleNamespace(shift=7.0, audio_shift=3.0))

            @staticmethod
            def load(*_a, **kw):
                observed["loads"] += 1
                observed["load_kwargs"] = kw
                return FakeNet()

        class FakeTrace:
            def __init__(self, _rank, path=None):
                self.data = {"initial": {"pswpout": 10}, "jobs": []}
                self.job = {"hot_idle": {"pswpout": 10, "allocated": 1024}}

            def begin(self, _tag):
                pass

            def end(self):
                pass

            def idle(self):
                self.job = {"hot_idle": {"pswpout": 10, "allocated": 1024}, "wall_s": 1.0}
                self.data["jobs"].append(self.job)

            def flush(self):
                pass

        class FakePlan:
            valid, identity_blocks, max_mandatory, required, k_sel = 27000, 0, 32, 32, 128
            measured_selection = None

            def __init__(self, cfg):
                self.step = -1
                self.cfg = cfg
                self.calls = []
                self.bounded_calls = []
                self.device_bounds = []
                self.V, self.A, self.L, self.nbN = 26000, 400, 600, 422
                self.ref_count = 0
                self.ref_spans = ()
                self.mandatory_mask = FakeTensor()

            @classmethod
            def from_sequence(cls, _seq, _pol):
                return cls(_pol)

            def is_sparse_step(self):
                return self.cfg.enabled and self.step not in self.cfg.dense_steps

        class FakeCacheState:
            def __init__(self, cfg):
                self.cfg = cfg
                self.step = -1
                self.history = []
                self.freed = False

            def free(self):
                self.freed = True

        class FakeProfile:
            def __init__(self, *_a):
                pass

            def report(self):
                return {"comm_ms": 5.0, "attention_calls": 40, "flash_calls": 40}

            def close(self):
                pass

        class FakeFlow:
            @staticmethod
            def run(
                net_fn,
                _seq,
                video,
                audio,
                first_frame,
                steps,
                video_shift,
                audio_shift,
                cache,
                limit,
                schedule=None,
                *,
                solver="euler",
            ):
                observed["anchors"].append(first_frame is not None)
                observed.setdefault("solvers", []).append((solver, steps, limit, cache.cfg.enabled))
                for _ in range(limit):
                    if cache.cfg.enabled:
                        cache.history.append({"skipped": False})
                    net_fn()
                return video, audio

        class FakePipe:
            @staticmethod
            def load_image(_path):
                return SimpleNamespace(resize=lambda size, _filter: size)

            @staticmethod
            def resizecrop(image, h, w):
                observed["anchor_geometry"] = (h, w)
                return image

            SIZES = {"540p": {"9:16": (512, 896)}}

            @staticmethod
            def parse_groups(_s):
                return []

            @staticmethod
            def Request(**kw):
                return SimpleNamespace(**kw)

            @staticmethod
            def tail_frames(fps):
                return 1 if fps == 25.0 else 0

            @staticmethod
            def AudioVAE(*_a):
                return object()

            class Magi2Pipeline:
                @staticmethod
                def _decode_audio(_dec, _audio_lat):
                    # Verify channel-last stereo [S, 2] returned from _decode_audio.
                    return FakeArray((88200, 2), b"pcm")

        @dataclass
        class FakeCacheCfg:
            enabled: bool = True
            pressure_test: bool = False
            steps: int = 16
            protected_steps: tuple = ()
            thresh: float = 0.11
            max_skips: int = 4
            allowed_steps: tuple = (6, 8, 10, 12)

        def fake_mux(frames, audio, fps, path, loudnorm=False):
            observed["mux_audio_shape"] = audio.shape
            path.write_bytes(b"mp4")
            return {"samples": len(audio)}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            anchor = root / "anchor.png"
            anchor.write_bytes(b"png")
            cfg = root / "req.json"
            cfg.write_text(
                json.dumps(
                    {
                        "resolution": "540p",
                        "seconds": 2,
                        "fps": 25,
                        "seed": 121,
                        "aspect_ratio": "9:16",
                        "images": {"9:16": str(anchor)},
                        "prompt": "test",
                    }
                ),
                encoding="utf-8",
            )
            run_dir = root / "out"
            args = unified_resident.parse_args(
                [
                    "--config",
                    str(cfg),
                    "--run-dir",
                    str(run_dir),
                    "--limit",
                    "2",
                    "--decode-probe",
                    "--no-replace-frame0",
                ]
            )
            fake_dist = FakeDist()
            deps = {
                "np": FakeNP,
                "Image": SimpleNamespace(Resampling=SimpleNamespace(LANCZOS=1)),
                "torch": FakeTorch,
                "dist": fake_dist,
                "MODEL": root,
                "versions": {},
                "usage": lambda: (32 * 2**20, 10),
                "snap": lambda: dict(pswpout=10, allocated=1024, reserved=2048, pinned_bytes=0, process_VmRSS=100),
                "prepare": lambda *_args: observed.setdefault("prepare_flags", []).append(_args[-1]) or {},
                "sm": FakeSM,
                "cx7_ring": SimpleNamespace(install=lambda _p: None),
                "flow": FakeFlow,
                "stream_load": SimpleNamespace(
                    streamed={}, advise_magi=lambda _r: observed.__setitem__("advise", True)
                ),
                "MagCacheConfig": FakeCacheCfg,
                "MagCacheState": FakeCacheState,
                "SparseConfig": SparseConfig,
                "SparsePlan": FakePlan,
                "geometry": lambda _c, _e, _g, _d: (
                    SimpleNamespace(total=27000, grid=(13, 56, 32)),
                    FakeTensor(shape=(48, 13, 56, 32)),
                    FakeTensor(shape=(100, 64)),
                ),
                "mux": fake_mux,
                "decode_video_sp4": lambda _v, _r, _d, _p, tail_dup=0, mixed=False: (
                    observed["mixed_flags"].append(mixed)
                    or (FakeArray((49 + tail_dup, 896, 512, 3)), {"tail": tail_dup, "mixed": mixed})
                ),
                "StepProfile": FakeProfile,
                "encode_media_encoder_only": lambda _p, _r, _t, _d, root=None: {
                    "request": {
                        "resolution": "540p",
                        "aspect_ratio": "9:16",
                        "fps": 25.0,
                        "seconds": 2.0,
                        "seed": 121,
                    },
                    "first_frame": FakeTensor(shape=(48, 1, 56, 32)) if _r.image else None,
                },
                "encode_text_streaming_tp4": lambda *_a, **_kw: (FakeTensor(), {"text_s": 0.1}),
                "Trace": FakeTrace,
                "parallel": SimpleNamespace(
                    init_distributed=lambda: "cuda:0",
                    rank=lambda: 0,
                    broadcast_object=lambda x: x,
                ),
                "pipe": FakePipe,
            }
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                res = unified_resident.run_resident(args, deps=deps)
            self.assertTrue(observed["advise"])
            self.assertTrue(observed["load_kwargs"]["indirect"])
            self.assertTrue(observed["load_kwargs"]["shard_dense"])
            self.assertEqual(observed["steps"], [(0, 0, 0), (1, 1, 1)])
            self.assertEqual(res["stage_c"]["tail"], 1)
            self.assertTrue(res["stage_c"]["probe_only"])
            self.assertEqual(res["stage_c"]["samples"], 88200)
            self.assertTrue((run_dir / "timings-rank0.json").is_file())
            self.assertTrue((run_dir / "stage_c.json").is_file())

            # The two measured steps follow a real two-step dense prefix.
            observed["steps"].clear()
            probe_args = unified_resident.parse_args(
                [
                    "--config",
                    str(cfg),
                    "--run-dir",
                    str(root / "two"),
                    "--probe-start",
                    "2",
                    "--limit",
                    "2",
                    "--decode-probe",
                ]
            )
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                probe = unified_resident.run_resident(probe_args, deps=deps)["timings"]
            self.assertEqual(observed["anchor_geometry"], (896, 512))
            self.assertTrue(json.loads((root / "two/stage_c.json").read_text())["frame0_replaced"])
            self.assertEqual(probe["total_model_evaluations"], 4)
            self.assertEqual(probe["measured_indices"], [2, 3])
            self.assertEqual([r["measured"] for r in probe["steps"]], [False, False, True, True])
            self.assertEqual(probe["steps"][2]["attention_kinds"], {"dense_sage": 36, "dense_bf16": 4})
            self.assertEqual(probe["steps"][3]["protected_layers"], [0, 1, 38, 39])
            self.assertTrue(probe["finite"])
            self.assertEqual(len(probe["video_sha256"]), 64)
            self.assertEqual(len(probe["audio_sha256"]), 64)
            # Full 16-step run into fresh directory invokes mux with [S, 2] stereo audio.
            args_full = unified_resident.parse_args(
                [
                    "--config",
                    str(cfg),
                    "--run-dir",
                    str(root / "out_full"),
                    "--limit",
                    "16",
                    "--no-replace-frame0",
                ]
            )
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                unified_resident.run_resident(args_full, deps=deps)
            self.assertEqual(observed["mux_audio_shape"], (88200, 2))

            jobs = root / "jobs.json"
            jobs.write_text(
                json.dumps(
                    [
                        {"id": "one", "config": "req.json"},
                        {"id": "two", "prompt": "text", "seconds": 2, "fps": 25},
                    ]
                ),
                encoding="utf8",
            )
            queued = unified_resident.parse_args(["--jobs", str(jobs), "--run-dir", str(root / "queue")])
            observed.update(loads=0, anchors=[], cleanup=0)
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                result = unified_resident.run_resident(queued, deps=deps)
            self.assertEqual(result["load_count"], 1)
            self.assertEqual(observed["loads"], 1)
            self.assertEqual(observed["anchors"], [True, False])
            self.assertEqual(observed["ep_config"], ("int8", 16))
            self.assertEqual(observed["mixed_flags"][-2:], [True, True])
            self.assertEqual(observed["cleanup"], 12)
            for row in result["jobs"]:
                self.assertEqual(
                    [v["point"] for v in row["cleanups"]],
                    ["post_stage_a", 2, 4, 15, "post_stage_b", "post_stage_c"],
                )
                self.assertEqual(row["resident_growth_bytes"], 0)
            for job_id in ("one", "two"):
                hygiene = json.loads((root / "queue" / job_id / "artifact_hygiene.json").read_text())
                self.assertEqual([h["file"] for h in hygiene], [".staged.mp4"])
            self.assertFalse(json.loads((root / "queue/two/stage_c.json").read_text())["frame0_replaced"])
            self.assertTrue(json.loads((root / "queue/one/stage_c.json").read_text())["frame0_replaced"])
            self.assertEqual(len(json.loads((root / "queue/residency-rank0.json").read_text())), 3)

            # Explicit v1.2 profile preserves legacy 4-cleanup cadence, W4A16 MoE, and FP32 VAE.
            queued_v12 = unified_resident.parse_args(
                ["--jobs", str(jobs), "--profile", "v1.2", "--run-dir", str(root / "queue_v12")]
            )
            observed.update(loads=0, anchors=[], cleanup=0)
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                result_v12 = unified_resident.run_resident(queued_v12, deps=deps)
            self.assertEqual(result_v12["load_count"], 1)
            self.assertEqual(observed["ep_config"], ("w4a16", 16))
            self.assertEqual(observed["mixed_flags"][-2:], [False, False])
            self.assertEqual(observed["cleanup"], 8)
            for row in result_v12["jobs"]:
                self.assertEqual([v["point"] for v in row["cleanups"]], [2, 4, 15, "post_stage_c"])

            # P0-01: Sequence above 200,000 padded tokens fails pre-Step-0 on v1.3 INT8 MoE,
            # but proceeds cleanly when falling back to --profile v1.2 or --moe-precision w4a16.
            deps_over_cap = dict(
                deps,
                geometry=lambda _c, _e, _g, _d: (
                    SimpleNamespace(total=200004, grid=(13, 56, 32)),
                    FakeTensor(shape=(48, 13, 56, 32)),
                    FakeTensor(shape=(100, 64)),
                ),
            )
            observed["steps"].clear()
            over_v13 = unified_resident.parse_args(
                ["--config", str(cfg), "--run-dir", str(root / "over_v13"), "--limit", "2"]
            )
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                with self.assertRaises(ValueError):
                    unified_resident.run_resident(over_v13, deps=deps_over_cap)
            self.assertEqual(observed["steps"], [])
            over_w4a16 = unified_resident.parse_args(
                [
                    "--config",
                    str(cfg),
                    "--run-dir",
                    str(root / "over_w4a16"),
                    "--moe-precision",
                    "w4a16",
                    "--limit",
                    "2",
                ]
            )
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                unified_resident.run_resident(over_w4a16, deps=deps_over_cap)
            self.assertEqual(len(observed["steps"]), 2)

            # v1.4 draft partial probe (--limit 2) MUST keep MagCache disabled, sync EP.total_steps=10,
            # and pre-warm rotation12 via prepare(..., True).
            observed["steps"].clear()
            observed["solvers"].clear()
            observed["prepare_flags"].clear()
            draft_probe = unified_resident.parse_args(
                [
                    "--config",
                    str(cfg),
                    "--profile",
                    "v1.4",
                    "--preset",
                    "draft",
                    "--run-dir",
                    str(root / "draft_probe"),
                    "--limit",
                    "2",
                    "--no-replace-frame0",
                ]
            )
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                draft_res = unified_resident.run_resident(draft_probe, deps=deps)
            self.assertEqual(observed["prepare_flags"], [True])
            self.assertEqual(observed["solvers"], [("unipc2", 10, 2, False)])
            self.assertEqual(observed["ep_config"], ("int8", 10))
            self.assertEqual(observed["steps"], [(0, None, 0), (1, None, 1)])
            self.assertEqual(draft_res["timings"]["comparable_group"], "draft-u10")

            # Reusing a non-empty run directory must fail fast.
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}):
                with self.assertRaises(RuntimeError):
                    unified_resident.run_resident(args, deps=deps)

    def test_resident_release_profiles(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "probe.json"
            cfg.write_text(json.dumps(dict(prompt="studio", image="portrait.png", seconds=2, seed=121)))
            options = ["--config", str(cfg), "--run-dir", str(root / "result"), "--dry-run"]

            def dry(*args):
                with contextlib.redirect_stdout(io.StringIO()):
                    return unified_resident.run_resident(unified_resident.parse_args([*options, *args]))

            latest = dry()
            self.assertEqual(
                (
                    latest["profile"],
                    latest["preset"],
                    latest["solver"],
                    latest["comparable_group"],
                    latest["local_q_bf16"],
                    latest["peer_qk"],
                    latest["moe_precision"],
                    latest["vae_dtype"],
                    latest["max_padded_tokens"],
                    latest["sparse_backend"],
                    latest["router"],
                    latest["router_tile"],
                    latest["tail_sage"],
                ),
                ("v1.4", "quality", "euler", "quality-e16", True, True, "int8", "bf16_conv", 200000, "a", "ieee", 8, 36),
            )
            draft = dry("--preset", "draft")
            self.assertEqual(
                (
                    draft["profile"],
                    draft["preset"],
                    draft["solver"],
                    draft["steps"],
                    draft["cache_steps"],
                    draft["dense_steps"],
                    draft["exact_steps"],
                    draft["comparable_group"],
                    draft["local_q_bf16"],
                    draft["peer_qk"],
                    draft["moe_precision"],
                    draft["vae_dtype"],
                    draft["tail_sage"],
                ),
                ("v1.4", "draft", "unipc2", 10, [], [0, 1, 9], [0, 1, 9], "draft-u10", True, True, "int8", "bf16_conv", 36),
            )
            u12 = dry("--preset", "custom", "--solver", "unipc2", "--steps", "12")
            self.assertEqual((u12["steps"], u12["dense_steps"], u12["cache_steps"]), (12, [0, 1, 2, 11], []))
            e10 = dry("--preset", "custom", "--allow-uncalibrated", "--solver", "euler", "--steps", "10", "--dense", "0", "1", "9")
            self.assertEqual((e10["solver"], e10["steps"], e10["dense_steps"], e10["cache_steps"]), ("euler", 10, [0, 1, 9], []))
            v13 = dry("--profile", "v1.3")
            self.assertEqual(
                (
                    v13["profile"],
                    v13["local_q_bf16"],
                    v13["peer_qk"],
                    v13["moe_precision"],
                    v13["vae_dtype"],
                    v13["max_padded_tokens"],
                    v13["sparse_backend"],
                    v13["router"],
                    v13["router_tile"],
                    v13["tail_sage"],
                ),
                ("v1.3", False, False, "int8", "bf16_conv", 200000, "a", "ieee", 8, 36),
            )
            v12 = dry("--profile", "v1.2")
            self.assertEqual(
                (
                    v12["profile"],
                    v12["moe_precision"],
                    v12["vae_dtype"],
                    v12["max_padded_tokens"],
                    v12["sparse_backend"],
                    v12["router"],
                    v12["router_tile"],
                    v12["tail_sage"],
                ),
                ("v1.2", "w4a16", "fp32", 262144, "a", "ieee", 8, 36),
            )
            modern = dry("--profile", "v1.1")
            self.assertEqual(modern["cache_steps"], [6, 8, 10])
            self.assertEqual(modern["dense_steps"], [0, 1, 2, 3, 15])
            self.assertEqual(modern["exact_steps"], [0, 1, 15])
            self.assertTrue(modern["protect_id_refs"])
            self.assertEqual((modern["attn_backend"], modern["sparse_backend"]), ("sage", "c1"))
            explicit = dry(
                "--profile",
                "v1.1",
                "--protect-id-refs",
                "--exact-steps",
                "0",
                "1",
                "15",
                "--dense",
                "0",
                "1",
                "2",
                "3",
                "15",
            )
            self.assertEqual(explicit, modern)
            old = dry("--profile", "v1.0")
            self.assertEqual((old["attn_backend"], old["sparse_backend"]), ("bf16", "bf16"))
            self.assertFalse(old["protect_id_refs"])
            self.assertEqual(old["cache_steps"], [6, 8, 10, 12])
            self.assertFalse(dry("--protect-all-refs")["protect_id_refs"])
            self.assertFalse(dry("--no-protect-id-refs")["protect_id_refs"])
            exact = dry("--no-sparse", "--cache-steps")
            self.assertEqual(exact["keep_frac"], 1.0)
            self.assertEqual(exact["attn_backend"], "bf16")
            self.assertFalse(exact["cache_steps"])
            self.assertFalse((root / "result").exists())
            for invalid in (
                ["--cache-steps", "4", "6", "8", "10"],
                ["--cache-steps", "12"],
                ["--dense", "0", "15"],
                ["--exact-steps", "0", "1"],
                ["--probe-start", "2", "--limit", "15"],
                ["--dense", "0", "1", "2", "2", "15"],
                ["--profile", "v1.1", "--moe-precision", "int8"],
                ["--profile", "v1.3", "--router", "base"],
                ["--steps", "10"],
                ["--preset", "draft", "--cache-steps", "4", "6"],
                ["--preset", "draft", "--steps", "12"],
                ["--preset", "custom", "--solver", "unipc2", "--steps", "10", "--cache-steps", "4", "6"],
                ["--preset", "custom", "--solver", "euler", "--steps", "10"],
                ["--preset", "custom", "--solver", "unipc2", "--steps", "8"],
                ["--profile", "v1.3", "--preset", "draft"],
                ["--profile", "v1.3", "--solver", "unipc2"],
            ):
                with self.assertRaises(ValueError):
                    dry(*invalid)

    def test_queue_geometry_and_times(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            p = home / "queue.json"
            refs = [{"image_path": f"portrait-{i}.png"} for i in range(7)]
            src = {"prompt": "a quiet garden", "fps": 12.5, "width": 512, "height": 896, "frames": 65}

            def dry(entries, *flags):
                p.write_text(json.dumps(entries))
                args = unified_resident.parse_args(
                    ["--jobs", str(p), "--run-dir", str(home / "runs"), "--dry-run", *flags]
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    return unified_resident.run_resident(args)["jobs"]

            arr = dry([src, dict(src, reference_groups=refs[:1]), dict(src, reference_groups=refs)])
            self.assertEqual([x["reference_count"] for x in arr], [0, 1, 7])
            self.assertEqual([x["effective_protection"] for x in arr], [False, True, True])
            self.assertEqual((arr[0]["width"], arr[0]["height"], arr[0]["frames"]), (512, 896, 65))
            self.assertIsNone(arr[0]["image"])
            custom = dry(
                [src],
                "--preset",
                "custom",
                "--allow-uncalibrated",
                "--step-schedule",
                "1",
                "0.8",
                "0.4",
                "0.15",
                "0",
                "--tail-sage",
                "0",
            )[0]
            self.assertEqual(custom["steps"], 4)
            self.assertEqual(custom["cache_steps"], [])
            self.assertEqual(custom["measured_indices"], [0, 1, 2, 3])
            self.assertFalse((home / "runs").exists())
            for invalid in [
                [],
                [dict(src, id="../x")],
                [dict(src, id="One"), dict(src, id="one")],
                [dict(src, frames=0)],
                [dict(src, width=721)],
                [dict(src, reference_groups=[{}])],
                [dict(src, reference_groups=[{"image_path": "a", "audio_path": "b"}])],
            ]:
                with self.assertRaises(ValueError):
                    dry(invalid)
            for invalid in [
                ("--preset", "custom", "--allow-uncalibrated", "--step-schedule", "1", ".6", ".6", "0"),
                ("--preset", "custom", "--allow-uncalibrated", "--steps", "0"),
                ("--cache-steps", "10", "11"),
            ]:
                with self.assertRaises(ValueError):
                    dry([src], *invalid)

    def test_v12_transitions_and_sage(self):
        from magi2_gb10.runtime.job_spec import (
            MAX_INT8_MOE_TOKENS,
            cleanup_reason,
            lockstep_cleanup_reason,
            validate_int8_moe_tokens,
        )
        from magi2_gb10.runtime.mask_layout import SparseConfig, MaskLayout

        self.assertEqual(MAX_INT8_MOE_TOKENS, 200000)
        validate_int8_moe_tokens(1)
        validate_int8_moe_tokens(200000)
        for bad in (0, -1, 200001, True, False):
            with self.assertRaises(ValueError):
                validate_int8_moe_tokens(bad)

        use_int8_step = _load_pure_functions(
            "src/magi2_gb10/runtime/int8_moe.py", {"use_int8_step"}
        )["use_int8_step"]
        self.assertEqual([s for s in range(16) if use_int8_step(s, 16)], list(range(2, 15)))
        self.assertEqual([s for s in range(10) if use_int8_step(s, 10)], list(range(2, 9)))
        self.assertEqual([s for s in range(3) if use_int8_step(s, 3)], [])

        # Pure-math UniPC2 paired log-SNR invariant check (no torch required).
        import math as _math

        coupled = _load_pure_functions(
            "src/magi2_gb10/runtime/unipc.py", {"coupled_audio_sigma"}, {"math": _math}
        )["coupled_audio_sigma"]
        self.assertEqual(coupled(1.0, 7.0, 3.0)[0], 1.0)
        self.assertEqual(coupled(0.0, 7.0, 3.0)[0], 0.0)
        sa, _ = coupled(7.0 / 22.0, 7.0, 3.0)
        self.assertAlmostEqual(sa, 1.0 / 6.0, places=7)
        with self.assertRaises(ValueError):
            coupled(float("nan"), 7.0, 3.0)

        self.assertEqual([i for i in range(16) if cleanup_reason(i, 16, 6 * 2**20)], [2, 4, 15])
        self.assertEqual(cleanup_reason(7, 16, 6 * 2**20 - 1), "low_uma")
        self.assertEqual(
            lockstep_cleanup_reason(3, 16, 12 << 20, [(7 << 20, 3 << 30)]), "global_low_memfree"
        )
        self.assertIsNone(lockstep_cleanup_reason(3, 16, 12 << 20, [(8 << 20, 3 << 30)]))
        self.assertIsNone(lockstep_cleanup_reason(3, 16, 12 << 20, [(7 << 20, 2 << 30)]))
        self.assertEqual(lockstep_cleanup_reason(3, 16, 5 << 20, [(10 << 20, 1 << 30)]), "low_uma")
        self.assertEqual(
            [k for k in range(16) if lockstep_cleanup_reason(k, 16, 10 << 20, [(10 << 20, 0)])],
            [2, 4, 15],
        )
        cfg = SparseConfig(
            backend="sage",
            sparse_backend="a",
            tail_sage=36,
            keep_frac=0.30,
            dense_steps=(0, 1, 2, 3, 15),
            protect_id_refs=True,
        )
        self.assertEqual(
            [cfg.route(15, i, False) for i in range(40)],
            ["dense_bf16"] * 2 + ["dense_sage"] * 36 + ["dense_bf16"] * 2,
        )
        self.assertEqual(cfg.route(5, 2, True), "sparse_a")
        for refs in [[], [(32129, 32194)], [(32129, 32194), (32194, 32321), (32321, 32645)]]:
            layout = MaskLayout(
                valid=refs[-1][1] if refs else 32129,
                video_tokens=30464,
                audio_tokens=224,
                text_tokens=1441,
                frame_tokens=1792,
                num_frames=17,
                ref_spans=refs,
                cfg=cfg,
            )
            self.assertEqual(layout.identity_blocks > 0, bool(refs))
            self.assertLessEqual(layout.required, layout.k_sel)
            if not refs:
                self.assertEqual(layout.ref_quota, 0)

    def test_no_duplicate_dependency_shadow(self):
        import runpy

        helpers = runpy.run_path(str(REPO / "scripts/deps.py"))

        def item(key, version):
            return SimpleNamespace(metadata={"Name": key}, version=version, files=[])

        for wheels in [
            [item("comfy_kitchen", "0.2.41"), item("Comfy-Kitchen", "0.2.31")],
            [item("comfy-kitchen", "0.2.31"), item("COMFY_KITCHEN", "0.2.41")],
        ]:
            audit = helpers["inventory"](wheels)
            self.assertIsNone(audit["comfy-kitchen"])
            self.assertEqual(
                audit["duplicate_distributions"]["comfy-kitchen"]["versions"], ["0.2.31", "0.2.41"]
            )
        single = helpers["inventory"]([item("comfy-kitchen", "0.2.41")])
        self.assertEqual(single["comfy-kitchen"], "0.2.41")
        self.assertIn("comfy-kitchen", single["record_checks"])

    def test_real_reference_mask_and_v10_bytes(self):
        import hashlib

        spans = [
            (174893, 179093),
            (179093, 183189),
            (183189, 187269),
            (187269, 191349),
            (191349, 195429),
            (195429, 199509),
        ]

        def layout(**options):
            return MaskLayout(
                valid=199509,
                video_tokens=172800,
                audio_tokens=652,
                text_tokens=1441,
                frame_tokens=3600,
                num_frames=48,
                ref_spans=spans,
                cfg=SparseConfig(keep_frac=0.3, **options),
            )

        modern = layout(protect_id_refs=True)
        self.assertEqual((modern.identity_blocks, modern.required, modern.k_sel), (131, 526, 935))
        self.assertEqual((modern.nbM, modern.nbN, modern.at_m_lo, modern.at_m_hi), (1559, 3118, 1350, 1366))
        self.assertEqual(modern.identity_range, (2732, 2863))
        self.assertTrue(all(((m >> 2732) & ((1 << 131) - 1)).bit_count() == 131 for m in modern.rows[:1350]))
        self.assertEqual(layout(protect_all_refs=True).required, 701)
        # Compare every byte of the CPU-generated masks with the known 720p rank receipts.
        lut = [bytes((n >> i) & 1 for i in range(8)) for n in range(256)]
        for plan, expected in [
            (layout(), "b8612e0f9cf0a4a15139feceadd4f0e6dd7b92658881e2bc1b99a97b884b9aa7"),
            (modern, "c8902aa1750dfe68442678026193882c88c8fc47d44d5b4e8cf58dea7589159c"),
        ]:
            raw = plan.packed()
            stride = (plan.nbN + 7) // 8
            h = hashlib.sha256()
            for i in range(0, len(raw), stride):
                h.update(b"".join(lut[v] for v in raw[i : i + stride])[: plan.nbN])
            self.assertEqual(h.hexdigest(), expected)

    def test_reference_edges_and_fallback_dispatch(self):
        from typing import Optional

        for spans, n in [([], 0), ([(257, 301)], 1), ([(257, 301), (301, 330)], 2)]:
            m = MaskLayout(
                valid=spans[-1][1] if n else 257,
                video_tokens=192,
                audio_tokens=64,
                text_tokens=1,
                frame_tokens=96,
                num_frames=2,
                ref_spans=spans,
                cfg=SparseConfig(protect_id_refs=True),
            )
            self.assertEqual(m.k_sel, m.nbN)
            self.assertTrue(all(z >> (m.nbN - 1) for z in m.rows))
        # Stub only the device kernels. The real dispatcher must preserve the exact
        # byte payload for dense BF16 and legacy sparse BF16, including signed zero.
        payload = bytes.fromhex("008000000040803f0100c0ff")
        tensor = SimpleNamespace(Tensor=object, bfloat16="bf16")

        def arr(shape):
            return SimpleNamespace(
                shape=shape,
                ndim=len(shape),
                dtype="bf16",
                is_contiguous=lambda: True,
                device="cpu",
                stride=lambda _axis: 1,
            )

        calls = []

        def exact(*_args):
            calls.append("dense")
            return payload

        def old(*_args):
            calls.append("sparse")
            return payload

        dispatch = _load_pure_functions(
            "src/magi2_gb10/runtime/sparse_attn_sm121.py",
            {"sparse_attention_with_sinks"},
            dict(
                torch=tensor,
                SparsePlan=object,
                Optional=Optional,
                dense_attention_with_sinks=exact,
                _select_blocks=lambda *_args: None,
                bf16_bsa=old,
            ),
        )["sparse_attention_with_sinks"]
        tensors = (arr((37, 16, 128)), arr((37, 2, 128)), arr((37, 2, 128)), arr((16,)))
        self.assertIs(dispatch(*tensors, None), payload)
        cfg = SparseConfig(backend="bf16", sparse_backend="bf16")
        for want in (False, True):
            p = SimpleNamespace(
                valid=37, calls=[], layer_index=3, audit_selection=False, kind=lambda: cfg.route(5, 3, want)
            )
            self.assertEqual(dispatch(*tensors, p), payload)
        self.assertEqual(calls, ["dense", "dense", "sparse"])
        self.assertEqual(SparseConfig(enabled=False, backend="sage").route(3, 4, False), "dense_bf16")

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

        s540 = strips_fn(112, 4, 12)
        self.assertEqual([hi - lo for lo, hi, _, _ in s540], [34, 22, 22, 34])
        s720 = strips_fn(160, 4, 12)
        self.assertEqual([hi - lo for lo, hi, _, _ in s720], [46, 34, 34, 46])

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
        # Scope scan to git-tracked files so local .venv, cluster.env, and run outputs never cause false failures.
        try:
            tracked = [
                REPO / line
                for line in subprocess.check_output(
                    ["git", "-C", str(REPO), "ls-files"], text=True
                ).splitlines()
                if line.strip()
            ]
        except (OSError, subprocess.CalledProcessError):
            tracked = [
                p
                for p in sorted(REPO.rglob("*"))
                if p.is_file()
                and not any(
                    part in {".git", ".venv", "__pycache__", "runs", "inputs", "outputs"} for part in p.parts
                )
                and p.suffix != ".pyc"
            ]

        pat = re.compile(
            r"(?:\b192\.168\.\d+\.\d+\b"
            r"|\b10\.\d+\.\d+\.\d+\b"
            r"|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"
            r"|[A-Za-z]:\\Users\\[^\\\s\"'`]+"
            r"|/home/[A-Za-z0-9._-]+"
            r"|/Users/[A-Za-z0-9._-]+)",
            re.I,
        )
        hits = []
        for path in tracked:
            if not path.is_file():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for match in pat.finditer(txt):
                hits.append((str(path.relative_to(REPO)), match.group(0)))
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
