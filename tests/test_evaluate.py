import json

import torch

from src.evaluate import compute_metrics, top_k_accuracy, write_reports

LOGITS = torch.tensor([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0], [1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
LABELS = torch.tensor([0, 2, 2, 1])


def test_top_k_accuracy() -> None:
    assert top_k_accuracy(LOGITS, LABELS, 1) == 0.5  # samples 0 and 2 correct
    assert top_k_accuracy(LOGITS, LABELS, 2) == 0.75  # sample 1's label is 2nd
    assert top_k_accuracy(LOGITS, LABELS, 3) == 1.0


def test_metrics_recall_and_confusions() -> None:
    m = compute_metrics(LOGITS, LABELS, ["a", "b", "c"])
    assert m["per_class_recall"] == {"a": 1.0, "b": 0.0, "c": 0.5}
    assert sum(p["count"] for p in m["most_confused_pairs"]) == 2
    assert m["num_test_images"] == 4


def test_reports_are_written(tmp_path) -> None:
    m = compute_metrics(LOGITS, LABELS, ["a", "b", "c"])
    history = [{"epoch": 1, "train_loss": 1.0, "train_acc": 0.5, "val_loss": 1.1, "val_acc": 0.4}]
    write_reports(m, history, tmp_path)
    assert json.loads((tmp_path / "metrics.json").read_text())["top1"] == 0.5
    assert (tmp_path / "confusion_matrix.png").stat().st_size > 0
    assert (tmp_path / "training_curves.png").stat().st_size > 0
