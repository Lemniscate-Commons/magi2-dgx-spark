"""Paths are resolved once per process, after loading the cluster environment."""

import os
from pathlib import Path

MODEL = Path(os.environ.get("MAGI2_MODEL_DIR", "models")).expanduser().resolve()
SOURCE = Path(os.environ.get("MAGI2_SOURCE_DIR") or MODEL).expanduser().resolve()
UPSTREAM = Path(os.environ.get("MAGI2_UPSTREAM_DIR", "../MAGI-2")).expanduser().resolve()
CONFIG = UPSTREAM / "configs/magi2.json"
