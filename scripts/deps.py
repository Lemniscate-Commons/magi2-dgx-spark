"""Inventory all distributions and resolve duplicates by their actual RECORD files."""

import base64
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys

PACKAGES = """torch torchvision transformers safetensors flashinfer-python flash-attn
sageattention comfy-kitchen torchaudio soundfile av einops diffusers accelerate
sentencepiece tiktoken flash-linear-attention fla-core causal-conv1d imageio-ffmpeg
imageio tokenizers huggingface-hub pillow numpy triton nvidia-nccl-cu13""".split()


def normalize(name):
    return re.sub(r"[-_.]+", "-", name.lower())


def check_record(dist, module):
    """Check the module files of one wheel, ignoring unhashed generated entries."""
    files = dist.files or []
    prefix = module + "/"
    counts = {"version": dist.version, "checked": 0, "changed": 0, "missing": 0}
    for record in files:
        if not str(record).startswith(prefix) or not record.hash or record.hash.mode != "sha256":
            continue
        file = Path(dist.locate_file(record))
        if not file.is_file():
            counts["missing"] += 1
            continue
        with file.open("rb") as f:
            raw = hashlib.file_digest(f, "sha256").digest()
        value = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        counts["checked"] += 1
        if value != record.hash.value:
            counts["changed"] += 1
    try:
        spec = importlib.util.find_spec(module)
        counts["same_module"] = bool(
            spec
            and spec.origin
            and Path(spec.origin).resolve() == Path(dist.locate_file(prefix + "__init__.py")).resolve()
        )
    except (ImportError, ValueError):
        counts["same_module"] = False
    counts["matches"] = bool(
        counts["checked"] and counts["same_module"] and not counts["changed"] and not counts["missing"]
    )
    return counts


def inventory(distributions):
    groups = {}
    for d in distributions:
        name = d.metadata.get("Name")
        if name:
            groups.setdefault(normalize(name), []).append(d)
    report = {}
    duplicates = {}
    record_checks = {}
    for name in PACKAGES:
        group = groups.get(name, [])
        if len(group) < 2:
            if len(group) == 1:
                report[name] = group[0].version
                if name in ("comfy-kitchen", "transformers"):
                    rec = check_record(group[0], name.replace("-", "_"))
                    record_checks[name] = rec
                    if rec["checked"] and not rec["matches"]:
                        report[name] = None
            else:
                report[name] = None
            continue
        report[name] = None
        info = {"versions": sorted(d.version for d in group)}
        if name in ("comfy-kitchen", "transformers"):
            records = [check_record(d, name.replace("-", "_")) for d in group]
            info["records"] = sorted(records, key=lambda x: x["version"])
            matching = {z["version"] for z in records if z["matches"]}
            if len(matching) == 1:
                report[name] = next(iter(matching))
        duplicates[name] = info
    report.update(
        duplicate_distributions=duplicates,
        record_checks=record_checks,
        ffmpeg=shutil.which("ffmpeg"),
        python=sys.version.split()[0],
    )
    return report


if __name__ == "__main__":
    print(json.dumps(inventory(metadata.distributions()), indent=2))
