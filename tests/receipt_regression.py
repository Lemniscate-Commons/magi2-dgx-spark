"""Generate a small real H.264/AAC container and attack the receipt and its dependencies."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import shutil
import imageio_ffmpeg
import numpy as np
import torch

from magi2_gb10.runtime.delivery import bytes_hash, mux_verified
from magi2_gb10.runtime.issuer import issue
from magi2_gb10.runtime.receipt import verify, checked, check_levels, check_window, validate_pts

COMMIT = "a" * 40
PIN = "b" * 64


def write(path, data):
    path.write_text(json.dumps(data))


class Negative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.src = base = Path(cls.tmp.name)
        t = np.linspace(0, 1, 41, dtype=np.float32)[:, None, None]
        y = np.linspace(0, 1, 16, dtype=np.float32)[None, :, None]
        x = np.linspace(0, 1, 16, dtype=np.float32)[None, None, :]
        t, y, x = np.broadcast_arrays(t, y, x)
        frames = np.stack([
            (40 + 170 * (0.5 * x + 0.5 * t)).clip(0, 255),
            (50 + 150 * (0.5 * y + 0.5 * (1.0 - t))).clip(0, 255),
            (60 + 140 * (0.5 * (1.0 - x) + 0.5 * y)).clip(0, 255),
        ], axis=-1).astype(np.uint8)
        pcm = np.zeros((41 * 3528, 2), np.float32)
        pcm[:] = (.1 * np.sin(np.arange(len(pcm)) * .1))[:, None]
        for key, data in (("rgb", frames), ("pcm", pcm), ("aligned", pcm)):
            np.save(base / f"output.{key}.npy", data)
        audio = mux_verified(imageio_ffmpeg.get_ffmpeg_exe(), frames, pcm, 12.5, base / "output.mp4", True)
        write(base / "stage_a.json", dict(prompt_sha256=PIN, anchored=False))
        write(base / "stage_c.json", dict(audio=audio, frames=len(frames), samples=len(pcm),
              audio_samples_in=len(pcm), output_sha256=hashlib.sha256((base/"output.mp4").read_bytes()).hexdigest()))
        torch.save(dict(video=torch.zeros(1), audio=torch.ones(2), fps=12.5), base / "latents_opt.pt")
        for i in range(4):
            write(base / f"result-rank{i}.json", dict(rank=i, name="fixture", preset="draft", steps=10,
                  profile="v1.4", solver="unipc2", comparable_group="draft-u10",
                  full_generation=True, finite=True, socket_fallback=False, ib_channels=136,
                  resident_growth_bytes=0, pswpout_delta=0, pinned_growth_bytes=0, pinned_bytes=0,
                  rss_growth_bytes=0, generation_sha256=PIN, delivery_sha256=PIN,
                  execution_policy_sha256=PIN, weight_manifest_sha256=PIN,
                  video_sha256=bytes_hash(np.zeros(1,np.float32)), audio_sha256=bytes_hash(np.ones(2,np.float32))))
            write(base / f"steps-rank{i}.json", [{"step": j} for j in range(10)])
        write(base / "launch.json", dict(commit=COMMIT, run_id="fixture", exit_codes=[0]*4, weight_manifest_sha256=PIN))
        cls.pin = issue(base, COMMIT, PIN)
        verify(base, "receipt.json", cls.pin, COMMIT, PIN)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(self.src, self.root, dirs_exist_ok=True)

    def reject(self, name="receipt.json", commit=COMMIT, pin=None):
        with self.assertRaises(ValueError):
            verify(self.root, name, pin or self.pin, commit, PIN)

    def mutate_rank(self, **changes):
        path = self.root / "result-rank1.json"
        write(path, {**json.loads(path.read_bytes()), **changes})
        with self.assertRaises(ValueError):
            issue(self.root, COMMIT, PIN, "new.json")

    def test_22_contradictory_schedule(self):
        write(self.root / "steps-rank1.json", [{"step": j} for j in range(16)])
        self.mutate_rank(preset="quality", steps=16, solver="euler", comparable_group="quality-e16")

    def test_23_false_identity(self):
        for key, value in (("profile", "v1.3"), ("solver", "euler"), ("comparable_group", "quality-e16")):
            self.mutate_rank(**{key: value})

    def test_24_draft_with_skip(self):
        write(self.root / "steps-rank1.json", [{"step": j, "skipped": j == 6} for j in range(10)])
        with self.assertRaises(ValueError):
            issue(self.root, COMMIT, PIN, "unexpected.json")

    def test_25_last_duration_and_aac(self):
        from magi2_gb10.runtime.receipt import video_end
        from unittest.mock import patch
        with self.assertRaises(ValueError):
            video_end(0, 41*1024-1, 1023, 12800, 41, 12.5)
        with self.assertRaises(ValueError):
            video_end(0, 41*1024, 1023, 12800, 41, 12.5)
        with patch("magi2_gb10.runtime.exact_delivery.audio_packets", side_effect=ValueError("AAC timing")):
            with self.assertRaisesRegex(ValueError, "AAC timing"):
                issue(self.root, COMMIT, PIN, "bad-aac.json")

    def test_26_uncached_splice(self):
        from magi2_gb10.runtime import midclip_reroll as cut, edit_media as io

        plan = Path(self.enterContext(tempfile.TemporaryDirectory())) / "plan"
        plan.mkdir()
        row = dict(prompt="sample", reference_groups=[], image=None, width=16, height=16, frames=41,
                   seed=121, resolution="540p", aspect_ratio="1:1", seconds=3.28, fps=12.5, id="fixture")
        jobs = io.write_json(plan / "jobs.json", [row])
        cfg = dict(schema="reroll-plan-1", master=str(self.src), master_pin=self.pin, fps=12.5,
                   windows=cut.windows(41, 1, 38, [1, 38]), audio_policy="keep_master", fade_ms=0,
                   anchor=False, jobs_sha256=jobs, master_files=cut.recovery(self.src)["files"],
                   candidates={"fixture": dict(request_sha256=cut.request_id(row), seed=121)})
        stamp = io.write_json(plan / "plan.json", cfg)
        dest = plan.parent / "edited"
        with self.assertRaisesRegex(ValueError, "generation request"):
            cut.splice(plan, stamp, self.root, self.pin, dest)
        self.assertFalse(dest.exists())
        write(self.root/"stage_a.json", dict(prompt_sha256=PIN, anchored=False, conditioning_cache="off",
                                             reroll_request_sha256=cut.request_id(row)))
        (self.root/"receipt.json").unlink()
        child_pin = issue(self.root, COMMIT, PIN)
        keys = cut.splice(plan, stamp, self.root, child_pin, dest)
        facts = cut.verify(dest, keys["receipt_sha256"])
        self.assertIn("seam", facts)
        self.assertEqual(facts["l2"]["outside_modified_bytes"], 0)
        facts["seam"]["entry"]["rgb_mad"] += 1
        write(dest/"receipt.json", facts)
        with self.assertRaisesRegex(ValueError, "Derived receipt"):
            cut.verify(dest, io.sha(dest/"receipt.json"))

    def test_27_lab_d65(self):
        from magi2_gb10.runtime.shot_review import differences
        x = np.zeros((4, 3, 3), dtype=np.uint8)
        self.assertEqual(differences(x, x)["delta_e76_mean"], 0)
        y = differences(x, x + 255)
        self.assertEqual(y["rgb_mad"], 255)
        self.assertAlmostEqual(y["delta_e76_mean"], 100, places=3)

    def test_01_missing(self):
        (self.root / "result-rank2.json").unlink()
        self.reject()

    def test_02_duplicate(self):
        self.mutate_rank(rank=0)

    def test_03_wrong_commit(self):
        self.reject(commit="c"*40)

    def test_04_short(self):
        self.mutate_rank(full_generation=False, steps=2)

    def test_05_pixel(self):
        np.load(self.root / "output.rgb.npy", mmap_mode="r+")[0,0,0,0] = 1
        self.reject()

    def test_06_sample(self):
        np.load(self.root / "output.pcm.npy", mmap_mode="r+")[0,0] = .9
        self.reject()

    def test_07_pts(self):
        with self.assertRaises(ValueError):
            validate_pts([0, .08, .19], 12.5, 3)

    def test_08_loudness(self):
        for loud, peak in ((-15, -2), (-14, -1.4)):
            with self.assertRaises(ValueError):
                check_levels(dict(status="calibrated", target=-14, limiter_db=1., cor=.99),
                             dict(lufs=loud, dbtp=peak), 150000)

    def test_09_escape(self):
        with self.assertRaises(ValueError):
            checked(self.root, "../escape.json")

    def test_10_window(self):
        base = np.zeros((4,2,2,3), np.uint8)
        child = np.ones_like(base[:2])
        with self.assertRaises(ValueError):
            check_window(base, base, child, 1, 3)
        edited = base.copy()
        edited[1:3] = child
        check_window(base, edited, child, 1, 3)

    def test_11_health(self):
        for key in ("resident_growth_bytes", "pswpout_delta", "socket_fallback", "pinned_growth_bytes"):
            self.mutate_rank(**{key: 1})

    def test_12_bad_count(self):
        p = self.root / "receipt.json"
        d = json.loads(p.read_bytes())
        d["l4"]["samples"] -= 1
        write(p, d)
        self.reject(pin=hashlib.sha256(p.read_bytes()).hexdigest())

    def test_13_empty_result(self):
        write(self.root / "result-rank1.json", {})
        self.reject()

    def test_14_mp4_mutation(self):
        p = self.root / "output.mp4"
        data = bytearray(p.read_bytes())
        data[-1] ^= 1
        p.write_bytes(data)
        self.reject()

    def test_15_black_screen_rejected(self):
        rgb = np.load(self.root / "output.rgb.npy")
        pcm = np.load(self.root / "output.aligned.npy")
        black = np.zeros_like(rgb)
        audio = mux_verified(imageio_ffmpeg.get_ffmpeg_exe(), black, pcm, 12.5, self.root / "output.mp4", True)
        audio["rgb_sha256"] = bytes_hash(rgb)
        c = json.loads((self.root / "stage_c.json").read_bytes())
        c["audio"] = audio
        c["output_sha256"] = hashlib.sha256((self.root / "output.mp4").read_bytes()).hexdigest()
        write(self.root / "stage_c.json", c)
        with self.assertRaisesRegex(ValueError, "black|diverged|contrast"):
            issue(self.root, COMMIT, PIN, "forged.json")

    def test_16_swapped_frames_rejected(self):
        rgb = np.load(self.root / "output.rgb.npy")
        pcm = np.load(self.root / "output.aligned.npy")
        swapped = rgb[::-1].copy()
        audio = mux_verified(imageio_ffmpeg.get_ffmpeg_exe(), swapped, pcm, 12.5, self.root / "output.mp4", True)
        audio["rgb_sha256"] = bytes_hash(rgb)
        c = json.loads((self.root / "stage_c.json").read_bytes())
        c["audio"] = audio
        c["output_sha256"] = hashlib.sha256((self.root / "output.mp4").read_bytes()).hexdigest()
        write(self.root / "stage_c.json", c)
        with self.assertRaisesRegex(ValueError, "diverged|PSNR"):
            issue(self.root, COMMIT, PIN, "swapped.json")

    def test_17_nonmonotonic_pts_and_bad_frame_count(self):
        with self.assertRaises(ValueError):
            validate_pts([0.0, 0.08, 0.08], 12.5, 3)
        rgb = np.load(self.root / "output.rgb.npy")
        pcm = np.load(self.root / "output.aligned.npy")
        short = rgb[:-1].copy()
        short_pcm = pcm[:round(len(short) * 44100 / 12.5)].copy()
        mux_verified(imageio_ffmpeg.get_ffmpeg_exe(), short, short_pcm, 12.5, self.root / "short.mp4", True)
        from magi2_gb10.runtime.receipt import inspect_video
        with self.assertRaises(ValueError):
            inspect_video(self.root / "short.mp4", rgb, 12.5, len(short_pcm))

    def test_21_channel_major_original_pcm(self):
        from magi2_gb10.runtime.midclip_reroll import verify_bytes

        stereo = np.arange(2 * 8192, dtype=np.float32).reshape(2, -1).T
        self.assertTrue(stereo.flags.f_contiguous and not stereo.flags.c_contiguous)
        saved = stereo.copy(order="F")
        rgb = np.zeros((7, 2, 2, 3), dtype=np.uint8)
        verify_bytes(rgb, rgb, rgb[1:], 1, 6, rgb[0].nbytes, stereo, saved)
        saved.view("uint32")[-1, 1] ^= 1
        with self.assertRaisesRegex(ValueError, "PCM"):
            verify_bytes(rgb, rgb, rgb[1:], 1, 6, rgb[0].nbytes, stereo, saved)

    def test_20_short_term_meter_and_aac_ticks(self):
        from magi2_gb10.runtime.exact_delivery import _short_term, audio_packets

        pcm = np.load(self.root / "output.aligned.npy")
        self.assertTrue(-30 < _short_term(pcm[:3 * 44100]) < -5)
        self.assertEqual(audio_packets(self.root / "output.mp4", len(pcm))["stride"], 1024)

    def test_19_saturated_bt709(self):
        from magi2_gb10.runtime.receipt import inspect_video

        rgb = np.full((41, 48, 64, 3), [199, 40, 120], dtype=np.uint8)
        pcm = np.load(self.root / "output.aligned.npy")
        path = self.root / "saturated.mp4"
        mux_verified(imageio_ffmpeg.get_ffmpeg_exe(), rgb, pcm, 12.5, path, True)
        result = inspect_video(path, rgb, 12.5, len(pcm))
        self.assertLess(result["max_luma_diff"], 4.0)
        self.assertGreater(result["mean_psnr_db"], 34.0)

    def test_18_exact_1024_aac_packets(self):
        import av
        pts = []
        with av.open(str(self.root / "output.mp4")) as f:
            a = f.streams.audio[0]
            for pkt in f.demux(a):
                if pkt.pts is not None:
                    pts.append(int(pkt.pts))
        steps = [b - a for a, b in zip(pts, pts[1:])]
        self.assertTrue(len(steps) > 100)
        self.assertEqual(set(steps), {1024})


if __name__ == "__main__":
    unittest.main()
