"""Local size and SHA-256 pins for the model, codecs, config and text encoder."""

import hashlib
import json
from importlib.resources import files


PINS = json.loads(files(__package__).joinpath("manifest.json").read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, name):
    size, expected = PINS[name]
    if path.stat().st_size != size or sha(path) != expected:
        raise ValueError(f"checkpoint mismatch: {name}")
