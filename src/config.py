"""Lecture centralisée de params.yaml (source unique de configuration)."""
from functools import lru_cache
from pathlib import Path

import yaml

PARAMS_FILE = Path("params.yaml")


@lru_cache
def load_params(path: Path = PARAMS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
