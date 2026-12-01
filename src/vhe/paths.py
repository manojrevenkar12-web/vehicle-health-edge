from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


@cache
def load(name: str) -> dict:
    return yaml.safe_load((CONFIG / f"{name}.yaml").read_text())
