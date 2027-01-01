"""Byte-level edit controls using only the standard library."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase


class RerollTests(TestCase):
    def setUp(self):
        from magi2_gb10.runtime import midclip_reroll as edit
        from magi2_gb10.runtime import edit_media

        self.edit, self.io = edit, edit_media

    def test_exact_write_and_overgeneration(self):
        for n in (37, 41, 49, 53):
            w = self.edit.windows(189, 73, 73+n, [73, 73+n], 0)
            self.assertEqual(w["writeback_window"], [73, 73+n])
            self.assertEqual(w["gen_window"], [73, 73+n+4])
        w = self.edit.windows(189, 110, 147, [0, 111, 148, 189], 1)
        self.assertEqual(w["writeback_window"], [111, 148])
        self.assertEqual(self.edit.windows(189, 73, 111, [73, 111], 0)["gen_window"], [73, 114])
        for a, b, cuts, tol in ((0, 189, [0, 189], 0), (111, 148, [110, 112, 148], 1),
                                (73, 148, [73, 111, 148], 0), (2, 53, [1, 53], 0),
                                (0, 191, [0, 191], 0), (5, 4, [4, 5], 0)):
            with self.assertRaises(ValueError):
                self.edit.windows(189, a, b, cuts, tol)

    def test_only_active_frames_and_pcm(self):
        rgb = bytes(range(99))
        pcm = bytes(65)
        take = b"abc" * 14
        x = rgb[:9] + take[:30] + rgb[39:]
        self.edit.verify_bytes(rgb, x, take, 3, 13, 3, pcm, pcm)
        for pos in (0, 8, 21, 39, 98):
            mutated = bytearray(x)
            mutated[pos] ^= 1
            with self.assertRaises(ValueError):
                self.edit.verify_bytes(rgb, mutated, take, 3, 13, 3, pcm, pcm)
        with self.assertRaises(ValueError):
            self.edit.verify_bytes(rgb, x, take, 3, 13, 3, pcm, bytes(64)+b"x")
        with self.assertRaises(ValueError):
            self.edit.verify_bytes(rgb, x, take[:29], 3, 13, 3, pcm, pcm)

    def test_strided_channel_and_last_sample(self):
        # A non-C-contiguous stream exercises the same buffer protocol as
        # channel-major model PCM. Compare samples in logical playback order.
        interleaved = bytearray(range(32))
        pcm = memoryview(interleaved)[1::2]
        take = bytes(41)
        self.edit.verify_bytes(bytes(60), bytes(60), take, 1, 38, 1, pcm, bytes(pcm))
        expected = bytes(pcm)
        interleaved[-1] ^= 1
        with self.assertRaisesRegex(ValueError, "PCM"):
            self.edit.verify_bytes(bytes(60), bytes(60), take, 1, 38, 1, expected, pcm)

    def test_rollback_pin_and_immutable_parent(self):
        with TemporaryDirectory() as temp:
            tmp = Path(temp)
            parent = tmp/"master"
            parent.mkdir()
            for name in self.edit.ORIGINALS:
                (parent/name).write_bytes(name.encode())
            manifest = self.edit.recovery(parent)
            pin = self.io.write_json(tmp/"rollback.json", manifest)
            dest = tmp/"restored"
            self.edit.rollback(tmp/"rollback.json", pin, dest)
            self.assertEqual(self.edit.recovery(dest)["files"], manifest["files"])
            with self.assertRaises(FileExistsError):
                self.edit.rollback(tmp/"rollback.json", pin, dest)
            with self.assertRaises(ValueError):
                self.edit.rollback(tmp/"rollback.json", pin, parent/"new")
            (parent/"output.rgb.npy").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                self.edit.rollback(tmp/"rollback.json", pin, tmp/"unsafe")
            self.assertFalse((tmp/"unsafe").exists())
            manifest["files"] = {}
            (tmp/"rollback.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                self.edit.rollback(tmp/"rollback.json", pin, tmp/"unsafe")

    def test_batch_ids_and_identity(self):
        self.assertEqual(self.edit.seeds("121,2027,3031"), [121, 2027, 3031])
        for bad in ("", "1,1", "-1", "1,", "0x10"):
            with self.assertRaises(ValueError):
                self.edit.seeds(bad)
        p = dict(prompt="后院", resolution="540p", aspect_ratio="9:16", seconds=3.28,
                 frames=41, fps=12.5, width=512, height=896, seed=121, image=None, reference_groups=[])
        a = self.edit.request_id(p)
        for opt in (dict(prompt="院"), dict(frames=37), dict(seed=122)):
            self.assertNotEqual(a, self.edit.request_id(dict(p, **opt)))
        with self.assertRaises(ValueError):
            self.edit.request_id(dict(p, reference_groups=[{"audio_path": "x"}]))
        self.assertTrue(self.edit.batch_args(Path("work"), "example", "draft", "inventory", "a"*64)
                        .count("--cond-cache-dir") == 1)
