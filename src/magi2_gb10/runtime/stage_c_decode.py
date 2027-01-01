"""Decode only after the entire DiT torchrun world has terminated."""

import argparse, json, time, gc
import numpy as np
from magi2_gb10.paths import MODEL
from pathlib import Path
from types import SimpleNamespace

from magi2_gb10.runtime.delivery import mux_verified
import torch
from magi2_gb10.runtime.attention_backend import install

install()
from inference.pipeline import pipeline as pipe


def mux(frames, audio, fps, path, loudnorm=False):
    return mux_verified(pipe.FFMPEG, frames, audio, fps, path, loudnorm)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="latents.pt")
    p.add_argument("--output", type=Path, default=Path("first-light.mp4"))
    p.add_argument("--video-decoder", choices=("turbo", "wan"), default="wan")
    p.add_argument("--turbo-fp32", action="store_true")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--trim-tail-dup", action="store_true")
    p.add_argument("--loudnorm", action="store_true")
    a = p.parse_args()
    root = MODEL
    data = torch.load(a.input, map_location="cpu", weights_only=True)
    device = torch.device("cuda:0")
    torch.cuda.init()
    start = time.perf_counter()
    dtype = torch.float32 if a.turbo_fp32 or a.video_decoder == "wan" else torch.bfloat16
    vae = (
        pipe.get_turbo_vaed(root / "turbo_vae", device, dtype)
        if a.video_decoder == "turbo"
        else pipe.get_vae2_2(str(root / "vae/Wan2.2_VAE.pth"), device, dtype)
    )
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    video = vae.decode(data["video"][None].to(device, dtype))[0]
    torch.cuda.synchronize()
    stats = dict(
        decoder=a.video_decoder,
        dtype=str(dtype),
        load_s=loaded - start,
        decode_s=time.perf_counter() - loaded,
        native=video.shape[1],
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    chunks = []
    for x in video.split(8, 1):
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite decoder output")
        chunks.append(
            x.float().mul_(0.5).add_(0.5).clamp_(0, 1).mul_(255).add_(0.5).byte().permute(1, 2, 3, 0).cpu()
        )
    tail = 0 if a.trim_tail_dup else pipe.tail_frames(data["fps"])
    stats.update(tail=tail)
    if a.raw:
        np.save(a.output.with_suffix(".rgb.npy"), torch.cat(chunks).numpy())
    frames = torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()
    del video, x, vae, chunks
    gc.collect()
    torch.cuda.empty_cache()
    decoder = SimpleNamespace(device=device)
    decoder.audio_vae = pipe.AudioVAE(root / "ear_vae", root / "base/audio_latent_stats.safetensors", device)
    audio = pipe.Magi2Pipeline._decode_audio(decoder, data["audio"])
    samples = round(len(frames) * 44100 / data["fps"])
    stats.update(audio_samples_in=len(audio), samples=samples)
    if a.raw:
        np.save(a.output.with_suffix(".pcm.npy"), audio)
    audio = np.pad(audio[:samples], ((0, max(0, samples - len(audio))), (0, 0)))
    print(stats)
    a.output.with_suffix(".decode.json").write_text(json.dumps(stats, indent=2))
    if not np.isfinite(audio).all():
        raise ValueError("nonfinite decoded audio")
    print("decoded", frames.shape, audio.shape, "peak", torch.cuda.max_memory_allocated())
    mux(frames, audio, data["fps"], a.output, a.loudnorm)


if __name__ == "__main__":
    main()
