"""Small rank roots model independently transferred bytes, never a live job."""
from hashlib import sha256
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from magi2_gb10.quant import stage
from magi2_gb10.runtime import provenance as prov, unified_resident as app, job_spec


class PublicCollection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pin = "a"*64
        self.rev = "b"*40

    def test_public_inventory_and_validation(self):
        with patch.object(stage, "seal", return_value={"files": {}}):
            for rank in range(4):
                prefix = Path(f"ep4_ready/rank{rank}")
                names = {(prefix / rel).as_posix() for _, rel, _ in stage.plan(rank)}
                names.update(p.relative_to(stage.MODEL).as_posix() for _, p, _ in stage.media(rank))
                names.add((prefix/"text_encoder_tp4/model.safetensors").as_posix())
                self.assertSetEqual(names, prov.expected_files(self.root, rank))
                self.assertEqual(len(names), 119 if rank == 0 else 117)

    def test_legacy_owns_exactly_one_more_file(self):
        ranks = {str(i): dict.fromkeys(prov.expected_files(self.root, i), self.pin) for i in range(4)}
        path = self.root / "inventory.json"

        def load():
            data = json.dumps(dict(schema=1, ranks=ranks)).encode()
            path.write_bytes(data)
            return prov.load_inventory(self.root, 0, path, sha256(data).hexdigest())

        with patch.object(prov, "verify_files", return_value={}) as verify:
            load()
            for i in range(4):
                k = f"ep4_ready/rank{i}/quant_46/dense_0_1_38_39_mxfp8.safetensors"
                self.assertNotIn(k, ranks[str(i)])
                ranks[str(i)][k] = self.pin
            load()
            self.assertEqual(verify.call_args.args[-1], set(ranks["0"]))
            self.assertEqual(len(verify.call_args.args[-1]), 120)
            for k in ("vae/Wan2.2_VAE.pth", "ep4_ready/rank3/base/config.json"):
                old = ranks["3"].pop(k)
                with self.assertRaises(ValueError):
                    load()
                ranks["3"][k] = old
            ranks["1"]["unexpected"] = self.pin
            with self.assertRaises(ValueError):
                load()

    def test_single_name_and_content_addressing(self):
        cfg = self.root / "run.json"
        args = app.parse_args(["--config", str(cfg), "--run-dir", str(self.root/"single")])
        one, two = self.root/"left.png", self.root/"two.png"
        for p in (one, two):
            p.write_bytes(b"same contents")

        def case(img, ref):
            cfg.write_text(json.dumps(dict(id="other", prompt="Text", image=str(img),
                                           reference_groups=[dict(image_path=str(ref))])))
            name, spec = job_spec.queue(args)[0]
            self.assertEqual(name, "single")
            return app._summary(args, name, spec, self.root)["generation_sha256"]

        old = case(one, two)
        self.assertEqual(old, case(two, one))
        one.write_bytes(b"changed")
        self.assertNotEqual(old, case(one, two))
        self.assertNotEqual(old, case(two, one))
        with self.assertRaises(ValueError):
            job_spec.queue(app.parse_args(["--config", str(cfg), "--run-dir", "not safe!"]))

    def test_byte_copy_and_rejections(self):
        from magi2_gb10.runtime import collector as c
        for batch in (True, False):
            roots = [self.root / str(batch) / str(i) / "group" for i in range(4)]
            for i, root in enumerate(roots):
                job = root / "one" if batch else root
                job.mkdir(parents=True)
                row = dict(rank=i, name=job.name, weight_manifest_sha256=self.pin)
                (job/f"result-rank{i}.json").write_bytes(json.dumps(row).encode()+b"\r\n")
                (job/f"steps-rank{i}.json").write_bytes(b"[ ]\n")
                c.record(root, i, self.rev, self.pin, 0, batch)
            job = roots[0] / "one" if batch else roots[0]
            name = "one" if batch else None
            with self.assertRaises(ValueError):
                c.collect(roots, "../one", self.rev, self.pin)
            with self.assertRaises(ValueError):
                c.collect(roots, name, "c"*40, self.pin)
            with self.assertRaises(ValueError):
                c.collect([roots[0]]*4, name, self.rev, self.pin)
            source = roots[3] / "one" if batch else roots[3]
            f = source / "result-rank3.json"
            raw = f.read_bytes()
            f.write_bytes(raw.rstrip())
            with self.assertRaises(ValueError):
                c.collect(roots, name, self.rev, self.pin)
            self.assertFalse((job/"launch.json").exists())
            f.write_bytes(raw)
            c.collect(roots, name, self.rev, self.pin)
            self.assertEqual((job/f.name).read_bytes(), raw)
            self.assertEqual(json.loads((job/"launch.json").read_bytes())["run_id"], job.name)
            (job/"launch.json").write_bytes((job/"launch.json").read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                c.collect(roots, name, self.rev, self.pin)
