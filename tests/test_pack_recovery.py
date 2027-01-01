"""Tiny synthetic shards test the actual deep recovery path without PyTorch."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from magi2_gb10.quant import stage


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.layer = self.root / stage.layer(2)
        self.layer.mkdir(parents=True)
        key = stage.shard(4)
        self.raw = self.root / key
        self.raw.parent.mkdir()
        self.raw.write_bytes(b"base")
        digest = hashlib.sha256(b"base").hexdigest()
        files = {}
        for name in [stage.DENSE] + [stage.expert(i) for i in range(4)]:
            (self.layer / name).write_bytes(b"base")
            files[name] = {"size": 4, "sha256": digest}
        names = [f"rank{rank}.{key}" for rank in range(4) for key in ("W_gate_up", "W_down")]
        self.meta = dict(layer=2, source_shard=self.raw.name, source_size=4, files=files,
                         audit_nvfp4=dict.fromkeys(names, .995), audit_mxfp8=dict.fromkeys(names, .999),
                         min_mxfp8_cos=.999, min_nvfp4_cos=.995, world_size=4,
                         format="magi2_sm121_46_nvfp4_mxfp8_v1")
        (self.layer / "manifest.json").write_text(json.dumps(self.meta))
        self.enterContext(patch.object(stage, "ROOT", self.root))
        self.enterContext(patch.dict(stage.PINS, {key: (4, digest)}))
        self.enterContext(patch.object(stage, "quant_size", return_value=4))

    def test_deep_recovery_checks_source_and_all_shards(self):
        self.assertEqual(stage.seal(2, deep=True), self.meta)
        for file in [self.raw, *(self.layer / k for k in self.meta["files"])]:
            file.write_bytes(b"tamE")
            with self.assertRaises(ValueError):
                stage.seal(2, deep=True)
            file.write_bytes(b"base")
        self.assertEqual(stage.seal(2, deep=True), self.meta)
        if os.name == "posix":
            first = self.layer / stage.DENSE
            first.unlink()
            first.symlink_to(self.raw)
            with self.assertRaises(ValueError):
                stage.seal(2, deep=True)

    def test_no_unverified_resume(self):
        plan = stage.plan(0)
        (self.layer / stage.expert(3)).write_bytes(b"oops")
        with self.assertRaises(ValueError):
            next(plan)

    def test_incomplete_expert_metadata(self):
        self.meta["experts_checked_per_projection"] = 4
        (self.layer / "manifest.json").write_text(json.dumps(self.meta))
        with self.assertRaises(ValueError):
            stage.seal(2, deep=True)

    def test_durability(self):
        src, dest = self.root/"tmp", self.root/"final"
        src.write_bytes(b"hello")
        with patch.object(os, "fsync", side_effect=OSError("device fault")):
            with self.assertRaises(OSError):
                stage.durable_move(src, dest)
        self.assertFalse(dest.exists())
        stage.durable_move(src, dest)
        self.assertEqual(dest.read_bytes(), b"hello")
        src.write_bytes(b"other")
        with self.assertRaises(FileExistsError):
            stage.durable_move(src, dest)
        self.assertEqual(dest.read_bytes(), b"hello")

    def test_boolean_audit_rejected(self):
        for k in ("nvfp4", "mxfp8"):
            audit = self.meta["audit_"+k]
            new = dict(audit)
            new[next(iter(new))] = True
            self.meta["audit_"+k] = new
            (self.layer/"manifest.json").write_text(json.dumps(self.meta))
            with self.assertRaises(ValueError):
                stage.seal(2)
            self.meta["audit_"+k] = audit

    def test_split_interrupted_no_orphan(self):
        key = stage.split_header(2)[0]
        fake = {key: dict(shape=[8192, 6144], dtype="BF16", data_offsets=[0, 100663296])}
        with patch.object(stage, "header", return_value=(fake, 0)):
            with self.assertRaisesRegex(ValueError, "short split"):
                stage.extract(2)
        self.assertFalse(list(self.layer.glob("*.tmp")))

    def test_no_silent_none_pin(self):
        self.assertIn(stage.shard(41), stage.PINS)
        for name in ("base/model.safetensors.index.json", "base/config.json", "vae/Wan2.2_VAE.pth",
                     "ear_vae/pretrained_weight/ear_vae_44k.pyt", "turbo_vae/config.json",
                     "turbo_vae/model.safetensors", "text_encoder/model.safetensors.index.json"):
            self.assertIn(name, stage.PINS)
        with patch.dict(stage.PINS):
            del stage.PINS["vae/Wan2.2_VAE.pth"]
            with self.assertRaises((ValueError, KeyError)):
                list(stage.media(0))

    def test_no_optimized_away_guards(self):
        import ast
        tree = ast.parse((Path(stage.__file__).parent/"packing.py").read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(x, ast.Assert) for x in ast.walk(tree)))

    def test_encoder_rejects_drift_and_foreign_shards(self):
        folder = self.root/"text_encoder"
        folder.mkdir()
        names = [f"part-{i}.safetensors" for i in range(11)]
        def write_index(last):
            index = {str(i): n for i, n in enumerate(names[:-1]+[last])}
            (folder/"model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            return {"text_encoder/"+p.name: (p.stat().st_size, stage.sha(p)) for p in folder.iterdir()}
        for n in names:
            (folder/n).write_bytes(b"test")
        with patch.dict(stage.PINS, write_index(names[-1]), clear=True):
            stage.verify_encoder()
            (folder/names[0]).write_bytes(b"tamE")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                stage.verify_encoder()
        with patch.dict(stage.PINS, write_index("foreign.safetensors"), clear=True):
            with self.assertRaisesRegex(ValueError, "unexpected encoder"):
                stage.verify_encoder()
