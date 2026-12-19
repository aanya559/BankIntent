```python
"""Shared logging, seeding, hardware detection, and JSON/git utilities."""

from __future__ import annotations

import json
import logging
import os
import random
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or return a formatted logger without duplicate handlers."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(level)
    logger.propagate = False
    return logger


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)

    import torch

    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve computation device automatically ('auto', 'cuda', or 'cpu')."""
    import torch

    if preference == "cpu":
        return torch.device("cpu")

    if preference == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def get_git_commit_hash() -> str:
    """Return the current short git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"

    except Exception:
        return "unknown"


def save_json(data: Any, path: str | Path) -> Path:
    """Write JSON data cleanly with UTF-8 encoding and parent directory creation."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)

    return target


def load_json(path: str | Path) -> Any:
    """Load JSON file from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
```
