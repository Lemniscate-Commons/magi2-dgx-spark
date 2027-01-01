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
            for bad in ("max_split_size_mb:32, expandable_segments:True", "expandable_ segments:True", "expandable_segments : 1"):
                with self.assertRaises(ValueError):
                    resident.read_policy({key: bad})
            self.assertTrue(resident.read_policy({key: "expandable_segments : false"}).fuse_qk)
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

    def test_expected_files_binds_vae_all_four_ranks(self):
        from magi2_gb10.runtime.provenance import expected_files
        counts = [len(expected_files(Path("/models"), r)) for r in range(4)]
        self.assertEqual(counts, [119, 117, 117, 117])
        for r in range(4):
            items = expected_files(Path("/models"), r)
            self.assertIn("vae/Wan2.2_VAE.pth", items)
            if r == 0:
                self.assertIn("base/audio_latent_stats.safetensors", items)
                self.assertIn("ear_vae/pretrained_weight/ear_vae_44k.pyt", items)
            else:
                self.assertNotIn("base/audio_latent_stats.safetensors", items)
                self.assertNotIn("ear_vae/pretrained_weight/ear_vae_44k.pyt", items)

    def test_geometry_cli_overrides_config_seconds(self):
        from magi2_gb10.runtime.job_spec import _spec
        a = resident.parse_args(["--config", "req.json", "--run-dir", "runs", "--geometry", "512", "896", "65"])
        spec = _spec(a, dict(prompt="test", fps=12.5, seconds=5), Path("req.json"))
        self.assertEqual((spec["width"], spec["height"], spec["frames"]), (512, 896, 65))
        self.assertAlmostEqual(spec["seconds"], 5.2, places=6)
        b = resident.parse_args(["--config", "req.json", "--run-dir", "runs", "--geometry", "512", "896", "65", "--seconds", "5"])
        with self.assertRaises(ValueError):
            _spec(b, dict(prompt="test", fps=12.5), Path("req.json"))

    def test_allow_swap_controls_publish_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            for allow in (False, True):
                out = Path(tmp) / f"run-{allow}"
                out.mkdir()
                (out / ".staged.mp4").write_bytes(b"mp4-bytes")
                run = object.__new__(resident.ResidentRun)
                run.args = resident.parse_args(["--config", "req.json", "--run-dir", str(out)] + (["--allow-swap"] if allow else []))
                run.rank = 0
                run.root = out
                run.start_pages = 10
                run.load_count = 1
                run.inventory = None
                run.manifest = None
                run.checkpoints = [dict(pswpout=11, pinned_bytes=0, pinned_growth_bytes=0,
                                        rss_growth_bytes=0, resident_growth_bytes=0)]
                run.events = []
                run.guard = []
                run.writes = []
                run._phase_files = {"stage_a": [], "stage_b": [], "stage_c": []}
                run.d = SimpleNamespace(
                    Trace=lambda r, path: SimpleNamespace(data={"jobs": []}, flush=lambda: None),
                    versions={},
                )
                run.local = lambda fn, label="": fn()
                run.primary = lambda fn, label="": fn()
                run._phase = lambda name, fn: fn()
                run._collect = lambda: None
                run.checkpoint = lambda tag: None
                run.save = lambda path, data: None
                run.encode = lambda req, spec, o: {"request": spec}
                run.denoise = lambda cond, spec, o: (
                    {"video": object(), "audio": object()},
                    {"steps": [{}]*16, "finite": True, "latents_sha256": "a"*64, "video_sha256": "b"*64, "audio_sha256": "c"*64},
                )
                run.decode = lambda lat, spec, o: {"ok": True}
                def verify_fn(ok, label):
                    if not ok:
                        raise RuntimeError(label)
                run.verify = verify_fn
                spec = dict(config="req.json", prompt="p", image=None, reference_groups=[],
                            resolution="540p", aspect_ratio="9:16", seconds=5.0, fps=12.5,
                            seed=121, width=None, height=None, frames=None)
                from magi2_gb10.runtime.provenance import media_identity
                run.dist = SimpleNamespace(broadcast_object_list=lambda data, src: None)
                run._encoded_media = media_identity(spec)
                with patch.object(resident, "transport", return_value={"ib_channels": 136, "socket_fallback": False}):
                    if allow:
                        run.generate(None, spec, {})
                        self.assertTrue((out / "output.mp4").is_file())
                    else:
                        with self.assertRaisesRegex(RuntimeError, "swap"):
                            run.generate(None, spec, {})
                        self.assertFalse((out / "output.mp4").exists())
                        self.assertTrue((out / ".staged.mp4").is_file())

    def test_loudnorm_refusal_preserves_raw_artifacts(self):
        class _Arr:
            def __init__(self, shape):
                self.shape = tuple(shape)
                self.ndim = len(self.shape)

            def __len__(self):
                return self.shape[0]

            def __getitem__(self, item):
                if isinstance(item, slice):
                    n = len(range(*item.indices(self.shape[0])))
                    return _Arr((n,) + self.shape[1:])
                return _Arr(self.shape[1:])

        fake_np = SimpleNamespace(
            isfinite=lambda a: SimpleNamespace(all=lambda: True),
            pad=lambda a, pad_width: _Arr((a.shape[0] + pad_width[0][1],) + a.shape[1:]),
            save=lambda p, arr: Path(p).write_bytes(b"npy"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run = object.__new__(resident.ResidentRun)
            run.args = resident.parse_args(["--config", "req.json", "--run-dir", str(out), "--loudnorm"])
            run.rank = 0
            run.device = "cpu"
            run._phase_files = {"stage_c": []}
            saved_lat = {}
            def fake_save(obj, p):
                Path(p).write_bytes(b"latents")
                saved_lat["path"] = Path(p)
            def fail_mux(*a, **kw):
                raise ValueError("refused: AAC calibration needs listening review")
            run.dist = SimpleNamespace(broadcast_object_list=lambda arr, src=0: None)
            run.primary = lambda fn, label="": fn()
            run.d = SimpleNamespace(
                np=fake_np,
                torch=SimpleNamespace(save=fake_save),
                MODEL=Path(tmp),
                stream_load=SimpleNamespace(advise_magi=lambda m: None),
                decode_video_sp4=lambda *a, **kw: (_Arr((5, 16, 16, 3)), {}),
                pipe=SimpleNamespace(
                    SIZES={"540p": {"9:16": (16, 16)}},
                    AudioVAE=lambda *a, **kw: None,
                    Magi2Pipeline=SimpleNamespace(_decode_audio=lambda dec, audio: _Arr((17640, 2))),
                ),
                mux=fail_mux,
            )
            lat = {"video": _Arr((1, 2, 1, 1)), "audio": _Arr((1,))}
            spec = dict(width=16, height=16, frames=5, fps=12.5, seconds=0.4, resolution="540p", aspect_ratio="9:16", image=None)
            with self.assertRaisesRegex(ValueError, "refused"):
                run.decode(lat, spec, out)
            for name in ("latents_opt.pt", "output.rgb.npy", "output.pcm.npy", "output.aligned.npy"):
                self.assertTrue((out / name).is_file(), name)
            self.assertFalse((out / "output.mp4").exists())

    def test_open_run_resolves_nccl_logs_with_dotdot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sub" / "runs"
            root.mkdir(parents=True)
            (root / "nccl-rank1.log").write_text("ib")
            dotted = str(root / ".." / "runs" / "nccl-%h-%p.log")
            run = object.__new__(resident.ResidentRun)
            run.args = resident.parse_args(["--config", "req.json", "--run-dir", str(root)])
            run.root = root.resolve()
            run.consensus = lambda sig, label="": None
            run.primary = lambda fn, label="": fn()
            run.local = lambda fn, label="": fn()
            run.d = SimpleNamespace(pipe=SimpleNamespace(parse_groups=lambda s: [], Request=lambda **kw: kw))
            spec = dict(prompt="p", image=None, reference_groups=[], seconds=5.0, resolution="540p", aspect_ratio="9:16", fps=12.5, seed=121)
            with patch.dict("os.environ", {"NCCL_DEBUG_FILE": dotted}):
                run.check_queue([(None, spec)])
                (root / "stale.json").write_text("{}")
                with self.assertRaisesRegex(RuntimeError, "non-empty"):
                    run.check_queue([(None, spec)])
