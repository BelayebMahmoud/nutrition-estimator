"""Shared fixtures: the real config, and a tiny fake Food-101 folder so tests need no download."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import load_config


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture
def fake_images(tmp_path: Path) -> tuple[Path, list[str], list[str]]:
    """Images laid out like Food-101 (images/<class>/<id>.jpg); returns (dir, classes, ids)."""
    classes = ["pizza", "sushi"]
    ids = []
    rng = np.random.default_rng(0)
    for cls in classes:
        (tmp_path / cls).mkdir()
        for i in range(3):
            pixels = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / cls / f"{i}.jpg")
            ids.append(f"{cls}/{i}")
    # One grayscale image: Food-101 has a few, and the dataset must convert them to RGB.
    Image.fromarray(rng.integers(0, 255, (60, 80), dtype=np.uint8)).save(
        tmp_path / "pizza" / "gray.jpg"
    )
    ids.append("pizza/gray")
    return tmp_path, classes, ids
