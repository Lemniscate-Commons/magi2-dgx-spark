"""Verify rank-local files against a separately distributed, pinned inventory."""
from contextlib import contextmanager
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def freeze_frame(source, crop):
    # The upstream encoder accepts a path. Decode both copies from the same bytes.
    raw = Path(source).read_bytes()
    with TemporaryDirectory() as temp:
        copy = Path(temp) / ("input" + Path(source).suffix)
        copy.write_bytes(raw)
        yield str(copy), crop(str(copy)), hashlib.sha256(raw).hexdigest()


def identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def verify_files(root, files, expected):
    if not expected or set(files) != expected:
        raise ValueError("Weight inventory is incomplete or contains unexpected entries")
    identities = {}
    for name, digest in files.items():
        p = (root / name).resolve(strict=True)
        if not p.is_relative_to(root.resolve()) or not p.is_file():
            raise ValueError("Untrusted weight path")
        with p.open("rb") as f:
            before = identity(os.fstat(f.fileno()))
            actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != digest or before != identity(os.fstat(f.fileno())):
                raise ValueError(f"Weight digest mismatch: {name}")
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            identities[p] = before
    return identities


def expected_files(root, rank):
    prefix = f"ep4_ready/rank{rank}/"
    names = {"base/config.json", "base/model.safetensors.index.json", "text_encoder_tp4/model.safetensors"}
    names.update(f"base/model-{i:05d}-of-00041.safetensors" for i in (1, 2, 3, 40, 41))
    for i in range(2, 38):
        for item in ("shared_dense_mxfp8", "split_linear_bf16", f"rank{rank}_moe_nvfp4"):
            names.add(f"quant_46/layer_{i:02d}/{item}.safetensors")
    result = {prefix + name for name in names}
    result.add("vae/Wan2.2_VAE.pth")
    if rank == 0:
        result.update({"base/audio_latent_stats.safetensors",
                       "ear_vae/pretrained_weight/ear_vae_44k.pyt"})
    return result


def load_inventory(root, rank, manifest=None, pin=None):
    path = Path(manifest) if manifest else root / "ep4_ready/weights-v1.json"
    if not manifest and not pin and not path.exists():
        # A partial set of the original per-layer quantization manifests must fail closed.
        quant = root / f"ep4_ready/rank{rank}/quant_46"
        if not any(quant.glob("layer_*/manifest.json")):
            return None, None
        files = {}
        for i in range(2, 38):
            directory = quant / f"layer_{i:02d}"
            layer = json.loads((directory / "manifest.json").read_bytes())
            if layer["layer"] != i or layer["world_size"] != 4:
                raise ValueError("Inconsistent quantized layer")
            for item in ("shared_dense_mxfp8", f"rank{rank}_moe_nvfp4"):
                name = item + ".safetensors"
                files[(directory / name).relative_to(root).as_posix()] = layer["files"][name]["sha256"]
        verify_files(root, files, set(files))
        # A local quantizer receipt alone cannot attest the tokenizer, base or VAEs.
        return None, None
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != pin:
        raise ValueError("Provide the independent --weight-sha256 of the trusted manifest")
    data = json.loads(content)
    if type(data.get("schema")) is not int or data["schema"] != 1 or not isinstance(data.get("ranks"), dict) or set(data["ranks"]) != {"0", "1", "2", "3"}:
        raise ValueError("Invalid rank inventory")
    for i in range(4):
        entries = data["ranks"][str(i)]
        required = expected_files(root, i)
        old = f"ep4_ready/rank{i}/quant_46/dense_0_1_38_39_mxfp8.safetensors"
        if (not isinstance(entries, dict) or set(entries) not in (required, required | {old})
                or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in entries.values())):
            raise ValueError(f"Unexpected or incomplete manifest for rank {i}")
    files = data["ranks"][str(rank)]
    return digest, verify_files(root, files, set(files))


def check_open(path, fd, inventory):
    if inventory is not None and inventory.get(Path(path).resolve()) != identity(os.fstat(fd)):
        raise ValueError(f"Shard changed after verification: {Path(path).name}")


def media_identity(spec, *, dry=False):
    """Hash the ordered roles and bytes read by rank zero, independent of mount points."""
    def digest(value):
        path = Path(value)
        if dry and not path.exists():
            return "unresolved"
        with path.open("rb") as stream:
            before = identity(os.fstat(stream.fileno()))
            result = hashlib.file_digest(stream, "sha256").hexdigest()
            with path.open("rb") as check:
                if before != identity(os.fstat(stream.fileno())) or before != identity(os.fstat(check.fileno())):
                    raise ValueError("Media changed while hashing")
        return result

    body = dict(anchor=digest(spec["image"]) if spec.get("image") else None,
                references=[{k: digest(v) for k, v in group.items()} for group in spec["reference_groups"]])
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
