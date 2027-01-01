"""Reject a complete-looking preview or linter result with bad evidence."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from magi2_gb10.runtime import exact_delivery as exact, prompt_craft_linter as lint, edit_media as io


class Deliveries(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.configs = Path(__file__).resolve().parents[1] / "configs/public"
        self.a = json.loads((self.configs/"zh_teahouse_rain_540p5.json").read_bytes())

    def test_one_sample_short_and_missing_rank(self):
        count = 377 * 3528
        ranks = [dict(rank=i, full_generation=True, finite=True, preset="draft", pswpout_delta=0)
                 for i in range(4)]

        def run(raw=count, aligned=count, entries=None):
            return exact.preview_inputs((377, 896, 512, 3), 12.5, raw, aligned,
                                        ranks if entries is None else entries)

        with self.assertRaises(ValueError):
            run(count-1)
        with self.assertRaises(ValueError):
            run(1)
        with self.assertRaises(ValueError):
            run(aligned=count+1)
        with self.assertRaises(ValueError):
            run(entries=ranks[:-1])
        for k, v in (("finite", False), ("full_generation", False), ("preset", "quality"),
                     ("pswpout_delta", 1), ("rank", 1)):
            other = deepcopy(ranks)
            other[3][k] = v
            with self.assertRaises(ValueError):
                run(entries=other)
        self.assertEqual(run(count+8)["pcm_samples"], 1330056)

    def test_empty_line_and_numeric_id(self):
        text = "竖屏镜头记录茶馆里的茶汤涟漪和树影的移动。\n[0s-5s] \t\n声音：窗外传来一阵清脆的钟声。"
        self.assertFalse(lint.lint(dict(self.a, prompt=text))["passed"])
        for bad in (1, True, "../x", ""):
            with self.assertRaises(ValueError):
                lint.check([dict(self.a, id=bad)])
        del self.a["seconds"]
        self.assertTrue(lint.lint(self.a)["passed"])

    def test_chinese_config_queue(self):
        b = json.loads((self.configs/"zh_lantern_alley_540p5.json").read_bytes())
        self.assertNotEqual(self.a["prompt"], b["prompt"])
        self.assertEqual((b["resolution"], b["seconds"], b["fps"]), ("540p", 5, 12.5))
        queue = self.folder/"queue.json"
        for name, body in (("a", self.a), ("b", b)):
            (self.folder/f"{name}.json").write_text(json.dumps(body))
        queue.write_text(json.dumps({"jobs": [{"id": "first", "config": "a.json"},
                                              {"id": "second", "config": "b.json"}]}))
        rows = lint.check(lint.requests(queue))
        self.assertEqual([x["id"] for x in rows], ["first", "second"])
        queue.write_text('[{"id":5,"config":"a.json"}]')
        with self.assertRaises(ValueError):
            lint.check(lint.requests(queue))

    @unittest.skipUnless(os.name == "posix", "directory fsync is a POSIX operation")
    def test_publish_syncs_directory(self):
        import stat
        calls = []
        def inspect(fd):
            calls.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        with patch.object(io.os, "fsync", side_effect=inspect):
            with io.publish(self.folder/"done") as tmp:
                (tmp/"render").write_bytes(b"x")
        self.assertEqual(calls, [False, True])
