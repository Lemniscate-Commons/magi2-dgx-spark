"""No third-party imports are required for timing, lint and packet contracts."""
import json
from pathlib import Path
from unittest import TestCase


class DeliveryTests(TestCase):
    def test_duration_separation(self):
        from magi2_gb10.runtime import exact_delivery as exact

        self.assertEqual(exact.timeline([189, 189], 12.5)["pcm_samples"], 1323000)
        self.assertEqual(exact.timeline([189, 189], 12.5)["native_frames"], 375)
        self.assertEqual(exact.timeline([189, 189], 12.5)["twos_frames"], 750)
        for frames in ([377], [188, 187], [189, 187]):
            with self.assertRaises(ValueError):
                exact.timeline(frames, 12.5)
        with self.assertRaises(ValueError):
            exact.timeline([189, 189], 25)
        self.assertEqual(exact.preview_contract((377, 896, 512, 3), 12.5, "draft")["seconds"], 30.16)
        self.assertEqual(exact.preview_contract((377, 512, 896, 3), 12.5, "draft")["seconds"], 30.16)
        with self.assertRaises(ValueError):
            exact.preview_contract((377, 512, 512, 3), 12.5, "draft")
        for n in (375, 376, 378):
            with self.assertRaises(ValueError):
                exact.preview_contract((n, 896, 512, 3), 12.5, "draft")

    def test_packets_and_edges(self):
        from magi2_gb10.runtime import exact_delivery as exact

        pts = list(range(-1024, 1323000, 1024))
        self.assertEqual(exact.cadence(pts, 1323000)["stride"], 1024)
        for bad in (pts[:-1], pts[2:], pts[:5] + [pts[5] - 1] + pts[6:]):
            with self.assertRaises(ValueError):
                exact.cadence(bad, 1323000)
        for n in (-1, 1, 9, 41, 80):
            with self.assertRaises(ValueError):
                exact.fade_samples(n)
        self.assertEqual(exact.fade_samples(10), 441)
        self.assertEqual(exact.fade_samples(40), 1764)
        self.assertTrue(exact.loudness(-12, -14)["warn"])
        self.assertFalse(exact.loudness(-14, -12.5)["warn"])
        self.assertTrue(exact.loudness(None, -14)["warn"])

    def test_chinese_counter_and_multiseed(self):
        from magi2_gb10.runtime import prompt_craft_linter as lint

        self.assertEqual(lint.units("雨打青瓦", None), 4)
        self.assertEqual(lint.units("雨打青瓦", lambda text: [1, 2]), 2)
        p = Path(__file__).resolve().parents[1] / "configs/public/zh_teahouse_rain_540p5.json"
        job = json.loads(p.read_bytes())
        alt = dict(job, seed=2027, id="b")
        self.assertTrue(all(x["passed"] for x in lint.check([job, alt])))
        with self.assertRaises(ValueError):
            lint.check([job, dict(job, id="b")])
        for prompt in ("很短", job["prompt"].replace("2.5s", "2.2s", 1), job["prompt"] + " ref_3"):
            self.assertFalse(lint.lint(dict(job, prompt=prompt))["passed"])
