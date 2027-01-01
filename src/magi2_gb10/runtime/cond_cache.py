# SPDX-License-Identifier: Apache-2.0
"""Opt-in Stage-A cache. The cache directory must be private to a trusted user.

The on-disk envelope detects corruption and substitution across keys. It does
not authenticate a malicious writer. Hits never touch mtime. Eviction is FIFO.
"""

from contextlib import contextmanager
from dataclasses import asdict
from hashlib import file_digest, sha256
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import io
import json
import os
import re
import shutil
import stat
import struct
import sys


MAGIC = b"MG2COND2"
HEADER = struct.Struct("!8s32s")
HEX = re.compile("[0-9a-f]{64}")
PREFIX = "magi2-cond2-"


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode("utf-8")).hexdigest()


def _hash(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def supported(spec):
    groups = spec.get("reference_groups")
    return (not spec.get("enhance_prompt") and isinstance(spec.get("prompt"), str)
            and isinstance(groups, list) and all(isinstance(row, dict) and set(row) == {"image_path"}
                                                and row["image_path"] for row in groups))


@contextmanager
def snapshot(spec):
    """Key and encode the very same bytes, even across a source path replacement."""
    with TemporaryDirectory(prefix="magi2-media-") as tmp:
        def freeze(path, index):
            dest = Path(tmp) / (str(index) + Path(path).suffix)
            shutil.copyfile(path, dest)
            return str(dest)

        yield dict(spec, image=freeze(spec["image"], "frame") if spec.get("image") else None,
                   reference_groups=[{"image_path": freeze(row["image_path"], i)}
                                     for i, row in enumerate(spec["reference_groups"])])


def key(spec, *, geometry, layer, manifest, environment):
    if (not supported(spec) or not HEX.fullmatch(manifest or "") or not HEX.fullmatch(environment or "")
            or len(geometry) != 5 or min(geometry) <= 0 or layer < 0):
        raise ValueError("Incomplete Stage-A cache identity")

    def image(path):
        return [Path(path).suffix.lower(), _hash(path)]

    return digest(dict(schema=MAGIC.decode(), encoder=environment, target_last_layer=layer, weights=manifest,
                       prompt_utf8=spec["prompt"], geometry=geometry, resolution=spec["resolution"],
                       aspect=spec["aspect_ratio"], image=image(spec["image"]) if spec.get("image") else None,
                       references=[image(row["image_path"]) for row in spec["reference_groups"]]))


def environment_id(deps, rank):
    """Bind processors and encoder source as well as the separate tensor manifest."""
    import inspect
    from magi2_gb10.runtime import streaming_qwen_tp4, stage_a_encode_tp4, stage_c_sp4_decode
    from inference.model.vae2_2 import WanVAE_

    folder = deps.MODEL / f"ep4_ready/rank{rank}/text_encoder_tp4"
    assets = sorted((p.name, _hash(p)) for p in folder.iterdir()
                    if p.is_file() and p.suffix not in (".safetensors", ".bin"))
    versions = {}
    for name in ("transformers", "tokenizers", "Pillow", "numpy", "torchvision", "safetensors"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    libraries = (streaming_qwen_tp4, stage_a_encode_tp4, WanVAE_, stage_c_sp4_decode,
                 deps.pipe, deps.pipe.JointTextEncoder,
                 deps.pipe.Magi2Pipeline, deps.pipe.resizecrop, deps.pipe.load_image)
    torch = deps.torch
    return digest(dict(assets=assets, python=sys.version, versions=versions, torch=str(torch.__version__),
                       cuda=torch.version.cuda, capability=torch.cuda.get_device_capability(),
                       cudnn=torch.backends.cudnn.version(), rank=rank,
                       matmul=torch.get_float32_matmul_precision(),
                       modules=[_hash(inspect.getfile(lib)) for lib in libraries]))


def rebind(payload, request):
    if not isinstance(payload, dict) or "request" in payload:
        raise ValueError("Stale request in conditioning")
    return dict(payload, request=asdict(request))


def serialize(torch, package):
    buf = io.BytesIO()
    torch.save({k: v for k, v in package.items() if k != "request"}, buf)
    return buf.getvalue()


def deserialize(torch, raw, request):
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    package = rebind(payload, request)
    if (set(payload) != {"text", "first_frame", "ref_images", "ref_audios", "ref_videos", "audio_parents"}
            or payload["ref_audios"] or payload["ref_videos"] or payload["audio_parents"]
            or len(payload["ref_images"]) != len(request.reference_groups)
            or (payload["first_frame"] is None) != (request.image is None)):
        raise ValueError("Unexpected conditioning layout")
    tensors = [payload["text"], *payload["ref_images"]]
    if request.image:
        tensors.append(payload["first_frame"])
    if any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_floating_point()
           or t.numel() == 0 or not torch.isfinite(t).all() for t in tensors):
        raise ValueError("Invalid cached tensor")
    return package


@contextmanager
def _exclusive(path):
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    if path.is_symlink():
        raise ValueError("Invalid cache writer lock")
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as f:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
        yield  # All descriptors (and the OS lock) are closed on exception or process exit.


def _sum(k, data):
    h = sha256(bytes.fromhex(k))
    h.update(data)
    return h.digest()


class Store:
    def __init__(self, directory, *, entries, max_bytes):
        root = Path(directory).expanduser()
        if root.is_symlink() or entries < 1 or max_bytes <= HEADER.size:
            raise ValueError("Invalid cache directory or limits")
        self.folder = root.resolve()
        self.entries, self.limit = entries, max_bytes

    def path(self, k):
        if not HEX.fullmatch(k):
            raise ValueError("Invalid cache key")
        path = self.folder / (PREFIX + k + ".bin")
        if path.is_symlink():
            raise ValueError("Unexpected symlink in cache")
        return path

    def items(self):
        files = [p for p in self.folder.glob(PREFIX + "*.bin")
                 if HEX.fullmatch(p.stem[len(PREFIX):]) and not p.is_symlink() and p.is_file()]
        return sorted(files, key=lambda p: (p.stat().st_mtime_ns, p.name))

    def get(self, k):
        path = self.path(k)
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(f.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or not HEADER.size < info.st_size <= self.limit):
                raise ValueError("Invalid cache entry")
            raw = f.read(info.st_size + 1)
        data = raw[HEADER.size:]
        if len(raw) != info.st_size or raw[:HEADER.size] != HEADER.pack(MAGIC, _sum(k, data)):
            raise ValueError("Corrupt or misplaced conditioning")
        return data

    def put(self, k, payload):
        target = self.path(k)
        size = len(payload) + HEADER.size
        if not payload or size > self.limit:
            return dict(stored=False, reason="size", entry_bytes=size)
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _exclusive(self.folder / (PREFIX + "writer.lock")):
            present = self.get(k)
            if present is not None:
                return dict(stored=False, reason="concurrent", entry_bytes=len(present) + HEADER.size)
            with NamedTemporaryFile(dir=self.folder, delete=False) as f:
                tmp = Path(f.name)
            try:
                with tmp.open("wb") as stream:
                    stream.write(HEADER.pack(MAGIC, _sum(k, payload)))
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                files = self.items()
                total = sum(p.stat().st_size for p in files)
                while files and (len(files) >= self.entries or total + size > self.limit):
                    victim = files.pop(0)
                    total -= victim.stat().st_size
                    victim.unlink()
                os.replace(tmp, target)
                if os.name == "posix":
                    fd = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                return dict(stored=True, entry_bytes=size, count=len(files) + 1, total_bytes=total + size)
            finally:
                tmp.unlink(missing_ok=True)
