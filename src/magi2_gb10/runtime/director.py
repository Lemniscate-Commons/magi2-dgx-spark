# SPDX-License-Identifier: Apache-2.0
"""Manual controls at solver boundaries and isolated, composition-only thumbnails."""
import os
from pathlib import Path
import stat


class Cancelled(Exception):
    def __init__(self, completed):
        super().__init__(f"Cancelled after {completed} forward boundaries")
        self.completed = completed


def _votes(value, gather):
    peers = gather(value)
    if len(peers) != 4 or any(x not in (0, 1) for x in peers):
        raise ValueError("Invalid four-rank control vote")
    return peers


def cancelled(path, gather):
    if path is None:
        return False
    # Vote on errors too, so a broken local marker cannot leave a peer waiting.
    try:
        local = 1 if stat.S_ISREG(Path(path).lstat().st_mode) else -1
    except FileNotFoundError:
        local = 0
    except OSError:
        local = -1
    return any(_votes(local, gather))


def headroom(free_kib, available_kib, gather):
    return all(_votes(int(free_kib >= 12 * 2**20 and available_kib >= 26 * 2**20), gather))


def positions(count):
    if count <= 0:
        raise ValueError("Empty preview")
    return sorted({round(i * (count - 1) / 9) for i in range(10)})


def thumbnail_shape(height, width):
    if min(height, width) <= 0:
        raise ValueError("Invalid latent geometry")
    scale = min(1., 32 / max(height, width), 24 / min(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def drop_decoder_pages(folder):
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    for name in ("config.json", "model.safetensors"):
        with (Path(folder) / name).open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


class PreviewSequence:
    """Only cloned, detached video tensors can reach the observer."""

    def __init__(self, source, selected, observe, execute=None):
        self.source = source
        self.selected = selected
        self.observe = observe
        self.execute = execute or (lambda fn: fn())
        self.index = -1

    def __getattr__(self, name):
        return getattr(self.source, name)

    def forward(self, model, video, video_t, audio, audio_t):
        result = self.source.forward(model, video, video_t, audio, audio_t=audio_t)
        self.index += 1
        if self.selected(self.index):
            self.execute(lambda: self.observe(self.index, video.detach().clone(), video_t.detach().clone(),
                                              result[0].detach().clone()))
        return result


def render(folder, step, video, video_t, velocity, out):
    """Decode reduced latents only. No audio, solver, model or reference state is accessed."""
    import torch
    from PIL import Image
    from inference.model.turbo_vaed import get_turbo_vaed

    target = thumbnail_shape(*video.shape[-2:])
    if target == tuple(video.shape[-2:]):
        raise ValueError("Refuse full-size in-residence previews")
    device = video.device
    with torch.random.fork_rng(devices=[device]), torch.no_grad():
        sigma = video_t.to(device=device, dtype=torch.float32).reshape(1, -1, 1, 1)
        estimate = video.float() - sigma * velocity.float()
        scaled = torch.nn.functional.interpolate(
            estimate.permute(1, 0, 2, 3), size=target, mode="bilinear", align_corners=False, antialias=True
        ).permute(1, 0, 2, 3).contiguous()
        del estimate, video, velocity
        try:
            decoder = get_turbo_vaed(str(folder), device, torch.bfloat16)
        finally:
            drop_decoder_pages(folder)
        frames = decoder.decode(scaled[None].to(torch.bfloat16))[0]
        count = 1 + 4 * (scaled.shape[1] - 1)
        h, w = (16*x for x in target)
        if tuple(frames.shape) != (3, count, h, w) or not bool(torch.isfinite(frames).all()):
            raise ValueError("Invalid thumbnail decode")
        picks = positions(count)
        selected = frames[:, picks].float().permute(1, 2, 3, 0)
        images = ((selected * .5 + .5).clamp_(0, 1) * 255).byte().cpu().numpy()
        del frames, selected, decoder
    folder = Path(out) / "previews" / f"step-{step:02d}"
    folder.mkdir(parents=True, exist_ok=False)
    for index, pixels in zip(picks, images):
        Image.fromarray(pixels).save(folder / f"f{index:03d}.png")
    return dict(step=step, state="thumbnail", width=w, height=h, frames=picks)
