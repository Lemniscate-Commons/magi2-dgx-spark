"""Portable Stage-A cache failure cases. No ML dependencies."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch


class CacheTests(TestCase):
    def setUp(self):
        from magi2_gb10.runtime import cond_cache as cc

        self.cc = cc
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        first, one, two = [self.base / f"{k}.png" for k in range(3)]
        for n, p in enumerate([first, one, two]):
            p.write_bytes(bytes([n]))
        self.spec = dict(prompt="雨后。", seed=1, image=str(first), resolution="540p", aspect_ratio="9:16",
                         reference_groups=[dict(image_path=str(one)), dict(image_path=str(two))])
        self.identity = dict(geometry=(512, 896, 189, 12.5, 15), layer=61, manifest="b"*64, environment="c"*64)
        self.store = cc.Store(self.base / "elsewhere", entries=2, max_bytes=180)

    def key(self, spec=None, **kw):
        return self.cc.key(self.spec if spec is None else spec, **{**self.identity, **kw})

    def test_misses_and_content_snapshots(self):
        k = self.key()
        refs = self.spec["reference_groups"]
        self.assertEqual(k, self.key(dict(self.spec, seed=2027)))
        for delta in (dict(prompt="雨后。 "), dict(image=None), dict(reference_groups=refs[::-1]),
                      dict(reference_groups=refs[:1]), dict(resolution="720p"), dict(aspect_ratio="1:1")):
            self.assertNotEqual(k, self.key(dict(self.spec, **delta)))
        for i in range(5):
            wh = list(self.identity["geometry"])
            wh[i] += 1
            self.assertNotEqual(k, self.key(geometry=wh))
        for field, v in [("layer", 60), ("manifest", "a"*64), ("environment", "d"*64)]:
            self.assertNotEqual(k, self.key(**{field: v}))
        with self.cc.snapshot(self.spec) as fixed:
            for name in ("0.png", "1.png", "2.png"):
                p = self.base / name
                before = p.read_bytes()
                p.write_bytes(b"x")
                self.assertNotEqual(k, self.key())
                self.assertEqual(k, self.key(fixed))
                p.write_bytes(before)
        self.assertFalse(Path(fixed["image"]).exists())

    def test_bypass_unsupported(self):
        self.assertFalse(self.cc.supported(dict(self.spec, enhance_prompt=True)))
        for row in ({"audio_path": "x"}, {"video_path": "x"}, {"image_path": "x", "other": 0}):
            self.assertFalse(self.cc.supported(dict(self.spec, reference_groups=[row])))
        self.assertFalse(self.cc.supported(dict(self.spec, reference_groups=None)))
        self.assertTrue(self.cc.supported(dict(self.spec, image=None, reference_groups=[])))
        with self.assertRaises(ValueError):
            self.key(manifest=None)

    def test_tamper_read_only_and_concurrent_writer(self):
        k = self.key()
        self.assertIsNone(self.store.get(k))
        self.store.put(k, b"payload")
        f = self.store.path(k)
        stamp = f.stat().st_mtime_ns
        with patch.object(os, "utime", side_effect=AssertionError):
            self.assertEqual(self.store.get(k), b"payload")
        self.assertEqual(f.stat().st_mtime_ns, stamp)
        with self.assertRaises(ValueError):
            self.store.path("../../escape")
        other = self.key(layer=60)
        self.store.path(other).write_bytes(f.read_bytes())
        with self.assertRaises(ValueError):
            self.store.get(other)
        f.write_bytes(f.read_bytes()[:-1] + b"z")
        with self.assertRaises(ValueError):
            self.store.get(k)
        with self.assertRaises(ValueError):
            self.store.put(k, b"replace")

    def test_eviction_and_exact_bounds(self):
        def key(i):
            return hashlib.sha256(bytes([i])).hexdigest()

        self.assertFalse(self.store.put(key(8), bytes(181))["stored"])
        self.store.put(key(0), b"0")
        self.store.put(key(1), b"1")
        self.store.put(key(2), b"2")
        self.assertEqual(len(self.store.items()), 2)
        self.assertLessEqual(sum(f.stat().st_size for f in self.store.items()), 180)
        payload = bytes(180 - self.cc.HEADER.size)
        self.assertTrue(self.store.put(key(3), payload)["stored"])
        self.assertEqual(self.store.get(key(3)), payload)
        self.assertEqual(len(self.store.items()), 1)
        self.assertFalse(self.store.put(key(4), payload + b"x")["stored"])
        with self.assertRaises(ValueError):
            self.cc.Store(self.base, entries=0, max_bytes=1024)

    def test_rebind(self):
        @dataclass
        class Request:
            seed: int

        pkg = {"text": ["features"]}
        self.assertEqual(self.cc.rebind(pkg, Request(3))["request"], {"seed": 3})
        self.assertNotIn("request", pkg)
        with self.assertRaises(ValueError):
            self.cc.rebind({"request": {}}, Request(2))


    def test_concurrent_first_writer_and_symlink(self):
        from concurrent.futures import ThreadPoolExecutor

        k = self.key()
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: self.store.put(k, b"committed"), range(3)))
        self.assertEqual(sum(x["stored"] for x in results), 1)
        self.assertEqual(self.store.get(k), b"committed")
        if os.name == "posix":
            other = self.key(layer=1)
            self.store.path(other).symlink_to(self.store.path(k))
            with self.assertRaises(ValueError):
                self.store.get(other)

    def test_cli_opt_in(self):
        from magi2_gb10.runtime.unified_resident import parse_args

        opts = ["--config", "input.json", "--run-dir", "run"]
        self.assertIsNone(parse_args(opts).cond_cache_dir)
        self.assertEqual(parse_args(opts + ["--cond-cache-dir", "cache"]).cond_cache_dir, "cache")
        with self.assertRaises(SystemExit):
            parse_args(opts + ["--cond-cache-mib", "0"])
