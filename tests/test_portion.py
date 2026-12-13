import numpy as np
from PIL import Image, ImageDraw

from src.portion import estimate_portion, fill_ratio, portion_label


def _plate(radius_fraction: float) -> Image.Image:
    """Synthetic photo: a textured 'food' disc on a plain background."""
    size = 200
    img = Image.new("RGB", (size, size), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    r = radius_fraction * size / 2
    c = size / 2
    draw.ellipse((c - r, c - r, c + r, c + r), fill=(180, 90, 40))
    return img


def test_label_thresholds() -> None:
    assert portion_label(0.1, 0.3, 0.55) == "small"
    assert portion_label(0.4, 0.3, 0.55) == "medium"
    assert portion_label(0.8, 0.3, 0.55) == "large"


def test_bigger_food_gives_bigger_ratio() -> None:
    assert fill_ratio(_plate(0.95)) > fill_ratio(_plate(0.4))


def test_uniform_image_does_not_crash() -> None:
    ratio = fill_ratio(Image.fromarray(np.full((50, 50, 3), 128, np.uint8)))
    assert 0.0 <= ratio <= 1.0


def test_estimate_returns_factor_from_config(cfg) -> None:
    out = estimate_portion(_plate(0.95), cfg["portion"])
    assert out["factor"] == cfg["portion"]["factors"][out["size"]]
