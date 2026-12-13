"""Pipeline test with an untrained checkpoint: checks plumbing and the low-confidence path."""

import pytest
import torch
from PIL import Image

from src.model import build_model
from src.predict import Estimator
from src.train import make_checkpoint


@pytest.fixture
def estimator(tmp_path, cfg) -> Estimator:
    classes = cfg["data"]["classes"]
    model = build_model(len(classes), cfg["model"]["trainable_blocks"], pretrained=False)
    path = tmp_path / "w.pt"
    # Same checkpoint builder as train.py, so a renamed key breaks this test, not the app.
    small = {**cfg["train"], "image_size": 64}  # small images keep the test fast
    torch.save(make_checkpoint(model, classes, small, epoch=1, val_acc=0.0), path)
    return Estimator(cfg, weights=path)


def test_returns_top3_sorted(estimator: Estimator) -> None:
    out = estimator.estimate(Image.new("RGB", (80, 60), (200, 120, 60)))
    confs = [t["confidence"] for t in out["top3"]]
    assert len(confs) == 3 and confs == sorted(confs, reverse=True)


def test_low_confidence_says_not_sure(estimator: Estimator) -> None:
    # An untrained 22-class model spreads probability thinly: well below the 0.5 threshold.
    out = estimator.estimate(Image.new("RGB", (80, 60), (200, 120, 60)))
    assert out["sure"] is False and out["dish"] is None and "Not sure" in out["message"]
    assert "nutrition" not in out


def test_manual_portion_override(estimator: Estimator, cfg) -> None:
    out = estimator.estimate(Image.new("RGB", (80, 60)), portion_override="large")
    assert out["portion"]["source"] == "manual"
    assert out["portion"]["factor"] == cfg["portion"]["factors"]["large"]


def test_nutrition_scaled_and_sourced(estimator: Estimator) -> None:
    small = estimator.nutrition_for("pizza", 0.7)
    large = estimator.nutrition_for("pizza", 1.5)
    assert large["kcal"] > small["kcal"]
    assert small["source"].startswith("USDA FDC")


def test_unknown_dish_is_flagged_not_guessed(estimator: Estimator) -> None:
    assert "error" in estimator.nutrition_for("not_a_dish", 1.0)
