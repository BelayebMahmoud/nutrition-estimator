"""Portion heuristic: how much of the photo the food occupies, via OpenCV GrabCut.

This is deliberately simple and only a suggestion: without a reference object or depth, a
single photo cannot measure grams. The app always lets the user override the result.
"""

from typing import Any

import cv2
import numpy as np
from PIL import Image


def fill_ratio(
    image: Image.Image, iters: int = 5, margin: float = 0.05, work_size: int = 256
) -> float:
    """Fraction of pixels GrabCut labels as foreground, starting from a centered rectangle."""
    rgb = np.array(image.convert("RGB"))
    scale = work_size / max(rgb.shape[:2])
    if scale < 1:  # GrabCut is slow on big photos; a small copy is enough for a ratio
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    mx, my = max(1, int(w * margin)), max(1, int(h * margin))
    rect = (mx, my, w - 2 * mx, h - 2 * my)
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT
        )
    except cv2.error:
        return 0.5  # flat/uniform images can break GrabCut; fall back to "medium"
    foreground = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    return float(foreground.mean())


def portion_label(ratio: float, small_max: float, large_min: float) -> str:
    """Map a fill ratio to small / medium / large using thresholds from config.yaml."""
    if ratio < small_max:
        return "small"
    if ratio > large_min:
        return "large"
    return "medium"


def estimate_portion(image: Image.Image, cfg: dict[str, Any]) -> dict[str, Any]:
    """Suggested portion size and its scaling factor, from the `portion` config block."""
    ratio = fill_ratio(image, cfg["grabcut_iters"], cfg["grabcut_margin"], cfg["work_size"])
    label = portion_label(ratio, cfg["small_max"], cfg["large_min"])
    return {"fill_ratio": round(ratio, 3), "size": label, "factor": cfg["factors"][label]}
