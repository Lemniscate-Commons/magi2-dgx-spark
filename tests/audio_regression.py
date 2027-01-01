"""Offline AAC readback and sample boundary checks. Requires the runtime media extras."""
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from magi2_gb10.runtime.delivery import calibrate, align_pcm, encode, inspect_audio


class AudioTests(unittest.TestCase):
    def test_edges(self):
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "encoded.m4a"
            for n in (132299, 132300, 132301, 30 * 44100):
                raw = np.zeros((n, 2), np.float32)
                with self.subTest(samples=n):
                    result = calibrate(ff, raw, path, True)
                    self.assertEqual(result["status"], "silent")
                    self.assertEqual(result["samples"], n)
                    self.assertEqual(result["short"], n < 132300)
                    self.assertEqual(len(inspect_audio(ff, path, n)[0]), n)
                    if n <= 132301:
                        raw[:, :] = (0.1 * np.sin(np.arange(n) * 0.1))[:, None]
                        self.assertEqual(calibrate(ff, raw, path, True)["status"],
                                         "short" if n < 132300 else "calibrated")
            raw = np.zeros((88200, 2), np.float32)
            raw[100] = 5
            impulse = calibrate(ff, raw, path, True)
            self.assertLessEqual(impulse["readback"]["dbtp"], -1.5)
            self.assertLess(impulse["attempts"][0]["gain_db"], 0)
            with self.assertWarnsRegex(RuntimeWarning, "WARNING"):
                calibrate(ff, raw, path, False)
            raw[0] = np.nan
            with self.assertRaises(ValueError):
                calibrate(ff, raw, path, True)

    def test_align(self):
        raw = np.ones((10, 2))
        self.assertEqual(align_pcm(raw, 9).shape, (9, 2))
        self.assertFalse(align_pcm(raw, 11)[-1].any())


if __name__ == "__main__":
    unittest.main()
