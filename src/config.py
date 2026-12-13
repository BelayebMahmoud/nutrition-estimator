"""Load config.yaml and make runs reproducible."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Read the YAML config; relative paths are resolved against the repo root."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Turn a config path (relative to the repo root) into an absolute path."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def seed_everything(seed: int) -> None:
    """Seed every random number generator we use, so runs can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init: derive each worker's seed from torch's, so augmentations repeat."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
