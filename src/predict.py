"""End-to-end prediction: image -> dish (top-3) -> portion -> nutrition for that serving.

Usage: python -m src.predict path/to/photo.jpg [--portion small|medium|large]
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.config import load_config, resolve
from src.dataset import build_transform
from src.model import build_model
from src.nutrition import load_table, scaled_nutrition
from src.portion import estimate_portion


class Estimator:
    """Loads the trained model and nutrition table once, then estimates many images."""

    def __init__(self, cfg: dict[str, Any], weights: str | Path | None = None) -> None:
        self.cfg = cfg
        ckpt = torch.load(resolve(weights or cfg["paths"]["best_weights"]), map_location="cpu")
        self.classes: list[str] = ckpt["classes"]
        # pretrained=False: the checkpoint already holds every weight, no download needed.
        self.model = build_model(
            len(self.classes), cfg["model"]["trainable_blocks"], pretrained=False
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.transform = build_transform(
            ckpt["image_size"], ckpt["mean"], ckpt["std"], False, cfg["train"]["augment"]
        )
        self.table = load_table(cfg["data"]["nutrition_table"])

    @torch.no_grad()
    def classify(self, image: Image.Image) -> list[dict[str, Any]]:
        """Top-k classes with softmax probabilities, highest first."""
        x = self.transform(image.convert("RGB")).unsqueeze(0)
        probs = self.model(x).softmax(dim=1)[0]
        k = min(self.cfg["inference"]["top_k"], len(self.classes))
        top = probs.topk(k)
        return [
            {"dish": self.classes[i], "confidence": round(float(p), 4)}
            for p, i in zip(top.values, top.indices, strict=True)
        ]

    def estimate(self, image: Image.Image, portion_override: str | None = None) -> dict[str, Any]:
        """Full pipeline result; portion_override ('small'/'medium'/'large') wins over GrabCut."""
        top = self.classify(image)
        best = top[0]
        sure = best["confidence"] >= self.cfg["inference"]["confidence_threshold"]
        if portion_override:  # the user knows better than the heuristic: skip GrabCut entirely
            factors = self.cfg["portion"]["factors"]
            portion = {"size": portion_override, "factor": factors[portion_override]}
            portion["source"] = "manual"
        else:
            portion = {**estimate_portion(image, self.cfg["portion"]), "source": "grabcut"}
        result: dict[str, Any] = {
            "dish": best["dish"] if sure else None,
            "confidence": best["confidence"],
            "sure": sure,
            "message": None
            if sure
            else "Not sure: please pick the dish from the top-3 suggestions.",
            "top3": top,
            "portion": portion,
        }
        if sure:
            result["nutrition"] = self.nutrition_for(best["dish"], portion["factor"])
        return result

    def nutrition_for(self, dish: str, factor: float) -> dict[str, Any]:
        """Serving nutrition for a class, or a flagged gap if the table lacks it (never guessed)."""
        if dish not in self.table.index:
            return {"error": f"No nutrition row for '{dish}' in the table"}
        row = self.table.loc[dish]
        return {
            **scaled_nutrition(row, factor),
            "base_portion_g": round(float(row["avg_portion_g"])),
            "source": row["source"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate dish and nutrition for one photo.")
    parser.add_argument("image")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--portion", help="small | medium | large (keys of portion.factors)")
    args = parser.parse_args()
    estimator = Estimator(load_config(args.config))
    print(json.dumps(estimator.estimate(Image.open(args.image), args.portion), indent=2))


if __name__ == "__main__":
    main()
