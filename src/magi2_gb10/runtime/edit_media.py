# SPDX-License-Identifier: Apache-2.0
"""Shared transactional media checks for derived renders.

A derived receipt links to its parent evidence. It never impersonates a new
four-rank run or claims that edited pixels came from a single latent tensor.
"""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    blob = (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    with path.open("xb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(blob).hexdigest()


def pinned(path, pin):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "Incorrect document pin")
    return json.loads(raw)


def source(root, pin):
    """Check a previously pinned, complete L0-L5 source with the original verifier."""
    from magi2_gb10.runtime.receipt import verify

    launch = pinned(root / "receipt.json", pin)["l0"]
    return verify(root, "receipt.json", pin, launch["commit"], launch["weight_manifest_sha256"])


def independent(out, *parents):
    out = Path(out)
    require(not any(out.resolve().is_relative_to(p.resolve()) for p in parents),
            "The destination must be outside every source tree")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)


@contextmanager
def publish(out, *parents):
    """Stage exclusively beside a new destination. Never overwrite an existing edit."""
    independent(out, *parents)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp) / "verified"
        work.mkdir()
        yield work
        for p in work.iterdir():
            if p.is_file():
                with p.open("r+b") as f:
                    os.fsync(f.fileno())
        independent(out, *parents)
        work.rename(out)
        if os.name == "posix":
            fd = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def array(path):
    import numpy as np

    return np.load(path, mmap_mode="r", allow_pickle=False)


def encode(root, rgb, pcm, fps, name="output.mp4"):
    from imageio_ffmpeg import get_ffmpeg_exe
    from magi2_gb10.runtime.delivery import mux_verified

    return mux_verified(get_ffmpeg_exe(), rgb, pcm, fps, root / name, True)


def readback(root, rgb, pcm, fps, audio, name="output.mp4"):
    from imageio_ffmpeg import get_ffmpeg_exe
    from magi2_gb10.runtime.delivery import bytes_hash, correlation, inspect_audio
    from magi2_gb10.runtime.receipt import check_levels, inspect_video

    media = root / name
    require(audio["samples"] == len(pcm) == round(len(rgb) * 44100 / fps)
            and bytes_hash(pcm) == audio["aligned_sha256"] and bytes_hash(rgb) == audio["rgb_sha256"]
            and fps == audio["fps"], "Timeline or mux inputs changed")
    pictures = inspect_video(media, rgb, fps, len(pcm))
    decoded, levels = inspect_audio(get_ffmpeg_exe(), media, len(pcm))
    require(levels == audio["readback"] and bytes_hash(decoded) == audio["decoded_sha256"]
            and abs(correlation(pcm, decoded) - audio["cor"]) <= 1e-6, "Audio readback mismatch")
    check_levels(audio, levels, len(pcm))
    return dict(audio=audio, video=pictures, output_sha256=sha(media))
