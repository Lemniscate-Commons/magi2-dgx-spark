"""CPU-only integration tests. No cluster file transfer, no model or GPU loads."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np
import torch
from magi2_gb10.runtime.stage_b_dit_ep4 import geometry, pipe, sm
from magi2_gb10.runtime.stage_c_decode import mux


def check_denoise():
    ec = sm.load_config(str(sm.CONFIG)).evaluation_config
    with patch.object(pipe.parallel, "world_size", return_value=4):
        for resolution, fps, seconds in [
            ("540p", 12.5, 2),
            ("540p", 25, 3),
            ("720p", 12.5, 2),
            ("720p", 25, 5),
        ]:
            args = SimpleNamespace(seed=42, resolution=resolution, fps=fps, aspect="16:9", seconds=seconds)
            seq, v, a = geometry({"text": torch.zeros(256, 5120, dtype=torch.bfloat16)}, ec, args, "cpu")
            print(resolution, fps, seconds, seq.valid, seq.total, v.shape, a.shape)
            if not (seq.total % 4 == 0):
                raise AssertionError('test_handoff: seq.total % 4 == 0')
            if seconds == 5:
                if not (seq.total == 115676):
                    raise AssertionError('test_handoff: seq.total == 115676')
            if resolution != "540p" or seconds != 2:
                continue
            steps = []

            def synthetic(x, text, coords, modality, time_features, valid):
                if not (torch.isfinite(coords).all() and text.size(0) >= 256):
                    raise AssertionError('test_handoff: torch.isfinite(coords).all() and text.size(0) >= 256')
                steps.append(float(time_features[0, 0]))
                return torch.zeros_like(x)

            out = pipe.denoise(
                synthetic,
                seq,
                video=v,
                audio=a,
                first_frame=None,
                steps=16,
                video_shift=ec.shift,
                audio_shift=ec.audio_shift,
            )
            if not (len(steps) == 16 and torch.equal(v, out[0]) and torch.equal(a, out[1])):
                raise AssertionError('test_handoff: len(steps) == 16 and torch.equal(v, out[0]) and torch.equal(a, out[1])')
    print("PASS official geometry and 16-step zero-velocity handoff")


def check_references(work):
    from magi2_gb10.runtime.stage_a_encode_tp4 import encode_media
    from PIL import Image

    image = str(work / "test.png")
    Image.new("RGB", (320, 500), (123, 42, 0)).save(image)
    req = pipe.Request(
        "ref_1 / figure_1", image, [{"image_path": image}], 2.0, "720p", "9:16", 25.0, 121, False
    )

    class FakeVAE:
        def encode(self, x):
            if not (x.dtype == torch.float32 and x.shape[:3] == (1, 3, 1)):
                raise AssertionError('test_handoff: x.dtype == torch.float32 and x.shape[:3] == (1, 3, 1)')
            return torch.ones(1, 48, 1, x.size(-2) // 16, x.size(-1) // 16)

    ec = sm.load_config(str(sm.CONFIG)).evaluation_config
    with (
        patch.object(pipe, "get_vae2_2", return_value=FakeVAE()),
        patch.object(pipe.parallel, "world_size", return_value=4),
    ):
        cond = encode_media(pipe, req, torch.ones(13, 5120, dtype=torch.bfloat16), "cpu")
        torch.save(cond, work / "cond.pt")
        cond = torch.load(work / "cond.pt", weights_only=True)
        seq, v, a = geometry(cond, ec, SimpleNamespace(**vars(req), aspect="9:16"), "cpu")
        if not (v.shape == (48, 13, 80, 45) and a.shape == (87, 64)):
            raise AssertionError('test_handoff: v.shape == (48, 13, 80, 45) and a.shape == (87, 64)')
        if not (seq.valid == 46800 + 87 + 13 + cond["ref_images"][0][0].numel()):
            raise AssertionError('test_handoff: seq.valid == 46800 + 87 + 13 + cond["ref_images"][0][0].numel()')

        def check(x, text, coords, modality, t, valid):
            if not (torch.all(x[:3600, :48] == 1) and torch.all(x[46900:valid, :48] == 1)):
                raise AssertionError('test_handoff: torch.all(x[:3600, :48] == 1) and torch.all(x[46900:valid, :48] == 1)')
            if not (torch.all(t[:3600, :32] == 1) and torch.all(t[:3600, 32:] == 0)):
                raise AssertionError('test_handoff: torch.all(t[:3600, :32] == 1) and torch.all(t[:3600, 32:] == 0)')
            return torch.ones_like(x)

        out, _ = pipe.denoise(
            check,
            seq,
            video=v,
            audio=a,
            first_frame=cond["first_frame"],
            steps=2,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
        )
        if not (torch.equal(out[:, :1], cond["first_frame"])):
            raise AssertionError('test_handoff: torch.equal(out[:, :1], cond["first_frame"])')
    print("PASS reference image rows and first frame held at t=0")


def check_mux(work):
    path = work / "fixture.mp4"
    mux(np.zeros((5, 32, 64, 3), np.uint8), np.zeros((17640, 2), np.float32), 12.5, path)
    with av.open(str(path)) as f:
        video = f.streams.video[0]
        audio = f.streams.audio[0]
        if not (video.codec_context.name == "h264" and audio.codec_context.name == "aac"):
            raise AssertionError('test_handoff: video.codec_context.name == "h264" and audio.codec_context.name == "aac"')
        if not (audio.codec_context.sample_rate == 44100 and video.codec_context.colorspace == 1):
            raise AssertionError('test_handoff: audio.codec_context.sample_rate == 44100 and video.codec_context.colorspace == 1')
        if not (len(list(f.decode(video=0))) == 5):
            raise AssertionError('test_handoff: len(list(f.decode(video=0))) == 5')
    print("PASS CPU mux and decode 5 frames BT.709 H.264 + AAC 44100")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        check_denoise()
        check_references(Path(d))
        check_mux(Path(d))
    if not (not torch.cuda.is_initialized()):
        raise AssertionError('test_handoff: not torch.cuda.is_initialized()')
