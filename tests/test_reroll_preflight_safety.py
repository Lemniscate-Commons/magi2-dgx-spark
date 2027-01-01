"""Portable checks for frozen requests, launcher resolution and explicit policies."""
from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from magi2_gb10.runtime import midclip_reroll as cut, edit_media as io, unified_resident as app


class Preflight(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.anchor, self.ref = self.root/"a.png", self.root/"r.png"
        self.anchor.write_bytes(b"anchor")
        self.ref.write_bytes(b"identity")
        self.job = dict(id="take", prompt="p", image=str(self.anchor),
                        reference_groups=[dict(image_path=str(self.ref))], seed=3, width=512,
                        height=896, frames=41, fps=12.5, seconds=3.28,
                        resolution="540p", aspect_ratio="9:16")
        self.digest = cut.request_id(self.job)
        jobs = io.write_json(self.root/"jobs.json", [self.job])
        self.pin = io.write_json(self.root/"plan.json", dict(schema="reroll-plan-1", fps=12.5,
            windows=cut.windows(189, 111, 148, [111, 148]), audio_policy="keep_master", anchor=True,
            jobs_sha256=jobs, candidates={"take": dict(request_sha256=self.digest, seed=3)}))

    def test_mutation_before_gpu(self):
        self.assertEqual(cut.checked_plan(self.root, self.pin)["fps"], 12.5)
        for path in (self.anchor, self.ref):
            raw = path.read_bytes()
            path.write_bytes(raw[::-1])
            with patch.object(cut.subprocess, "run") as run, self.assertRaises(ValueError):
                cut.main(["batch", "--plan", str(self.root), "--plan-pin", self.pin, "--run-id", "s",
                          "--weight-manifest", "inventory", "--weight-sha256", "1"*64])
            run.assert_not_called()
            path.write_bytes(raw)

    def test_orientation_and_required_policy(self):
        cut.validate_aspect("9:16", 512, 896)
        cut.validate_aspect("1:1", 384, 384)
        for aspect in ("16:9", "120:13", "9x16", "1:1"):
            with self.assertRaises(ValueError):
                cut.validate_aspect(aspect, 512, 896)
        with patch.object(cut, "plan") as planner, self.assertRaises(SystemExit):
            cut.main(["plan", "--master", "m", "--master-pin", "pin", "--prompt", "p", "--resolution",
                      "720p", "--start", "1", "--end", "38", "--cuts", "1,38", "--out", "stage"])
        planner.assert_not_called()

    def test_wheel_launcher(self):
        from magi2_gb10.runtime.midclip_reroll import launcher
        with patch.dict(os.environ, MAGI2_REPO=str(self.root)):
            with self.assertRaisesRegex(ValueError, "--launcher"):
                launcher(None)
            p = self.root/"scripts"/"run_unified.sh"
            p.parent.mkdir()
            p.touch()
            self.assertEqual(launcher(None), p.resolve())
            other = self.root/"elsewhere.sh"
            other.touch()
            self.assertEqual(launcher(other), other.resolve())

    def test_cache_off_stamp(self):
        instance = object.__new__(app.ResidentRun)
        instance.torch = instance.inventory = None
        instance.args = SimpleNamespace(save_artifacts=False)
        instance.device, instance.rank = "cpu", 0
        instance.d = SimpleNamespace(pipe=SimpleNamespace(), MODEL=Path("."),
            parallel=SimpleNamespace(broadcast_object=lambda value: value),
            encode_text_streaming_tp4=lambda *a, **kw: ("text", {}),
            encode_media_encoder_only=lambda *a, **kw: {"request": {}, "first_frame": None})
        instance.primary = lambda f, name: f()
        instance.consensus = lambda *a: None
        spec = dict(self.job, image=None)
        req = SimpleNamespace(**spec)
        with patch.object(app, "_digest", return_value=b"text"):
            instance._encode(req, req, spec, self.root, "off")
        info = json.loads((self.root/"stage_a.json").read_bytes())
        self.assertEqual(info.get("reroll_request_sha256"), cut.request_id(spec))
        self.assertNotIn("cache_key", info)

    def test_review_count(self):
        from magi2_gb10.runtime.midclip_reroll import review
        for n in (0, 1, 5):
            with self.assertRaises(ValueError):
                review(self.root, self.pin, [(str(self.root), self.pin)] * n, self.root/"result")

    def test_encoder_implementation_inputs(self):
        import ast
        import inspect
        from magi2_gb10.runtime import cond_cache

        code = ast.parse(inspect.getsource(cond_cache.environment_id))
        libraries = next(n.value for n in ast.walk(code) if isinstance(n, ast.Assign)
                         and any(getattr(k, "id", None) == "libraries" for k in n.targets))
        self.assertIn("stage_a_encode_tp4", ast.unparse(libraries))
        self.assertIn("WanVAE_", ast.unparse(libraries))
