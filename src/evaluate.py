"""Metrics and figures: top-1, top-3, per-class recall, confusion matrix, training curves."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed: figures are only saved to files
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix


def top_k_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """Share of samples whose true label is among the k highest scores."""
    k = min(k, logits.shape[1])
    top = logits.topk(k, dim=1).indices
    return (top == labels.unsqueeze(1)).any(dim=1).float().mean().item()


@torch.no_grad()
def predict_all(model: torch.nn.Module, loader, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model over a loader and return (logits, labels) on the CPU."""
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        all_logits.append(model(images.to(device)).cpu())
        all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, classes: list[str]) -> dict:
    """All numbers the report is allowed to quote come from this dictionary."""
    preds = logits.argmax(dim=1).numpy()
    y = labels.numpy()
    cm = confusion_matrix(y, preds, labels=list(range(len(classes))))
    recall = {
        c: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else 0.0 for i, c in enumerate(classes)
    }
    pairs = [
        {"true": classes[i], "predicted": classes[j], "count": int(cm[i, j])}
        for i in range(len(classes))
        for j in range(len(classes))
        if i != j and cm[i, j] > 0
    ]
    pairs.sort(key=lambda p: -p["count"])
    return {
        "top1": top_k_accuracy(logits, labels, 1),
        "top3": top_k_accuracy(logits, labels, 3),
        "num_test_images": int(len(y)),
        "num_classes": len(classes),
        "per_class_recall": recall,
        "most_confused_pairs": pairs[:5],
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }


def save_confusion_matrix(cm: list[list[int]], classes: list[str], path: Path) -> None:
    """Row-normalized heatmap: each row shows where one true class's images went."""
    cm = np.array(cm, dtype=float)
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    size = max(6, len(classes) * 0.45)
    fig, ax = plt.subplots(figsize=(size + 2, size))
    sns.heatmap(norm, xticklabels=classes, yticklabels=classes, cmap="Blues", vmin=0, vmax=1, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set, row-normalized)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_training_curves(history: list[dict], path: Path) -> None:
    """Loss and accuracy per epoch for train and val, to diagnose over/underfitting."""
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], marker="o", label="val")
    ax1.set_title("Loss")
    ax2.plot(epochs, [h["train_acc"] for h in history], marker="o", label="train")
    ax2.plot(epochs, [h["val_acc"] for h in history], marker="o", label="val")
    ax2.set_title("Top-1 accuracy")
    for ax in (ax1, ax2):
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_reports(metrics: dict, history: list[dict], out_dir: Path) -> None:
    """Write metrics.json, history.json and both figures into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_confusion_matrix(
        metrics["confusion_matrix"], metrics["classes"], out_dir / "confusion_matrix.png"
    )
    save_training_curves(history, out_dir / "training_curves.png")
