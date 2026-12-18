"""Configuration loaders and project path constants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Resolve repository root dynamically relative to this file (src/banking77/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIGS_DIR = PROJECT_ROOT / "configs"
DOCS_DIR = PROJECT_ROOT / "docs"

DEFAULT_SEED = 42
DATASET_ID = "PolyAI/banking77"
NUM_LABELS = 77


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in YAML config {cfg_path}, got {type(data).__name__}")
    return data
