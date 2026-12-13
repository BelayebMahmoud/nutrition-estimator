"""Train EfficientNet-B0 on the subset, keep the best epoch by validation accuracy, test once.

Usage:
    python -m src.train --config config.yaml           # full run (GPU recommended)
    python -m src.train --config config.yaml --smoke   # tiny CPU run to check the pipeline
"""

import argparse
import hashlib
import json
import time

import torch
from torch import nn

from src.config import load_config, resolve, seed_everything
from src.dataset import make_loaders
from src.evaluate import compute_metrics, predict_all, write_reports
from src.model import build_model, param_groups, set_train_mode


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    """One pass over the loader; trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    set_train_mode(model, training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += len(labels)
    return total_loss / seen, correct / seen


def make_checkpoint(
    model: nn.Module, classes: list[str], train_cfg: dict, epoch: int, val_acc: float
) -> dict:
    """Everything predict.py needs to rebuild the model without reading the training config."""
    return {
        "state_dict": model.state_dict(),
        "classes": classes,
        "image_size": train_cfg["image_size"],
        "mean": train_cfg["mean"],
        "std": train_cfg["std"],
        "epoch": epoch,
        "val_acc": val_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the dish classifier.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true", help="2 classes, 20 images each, 1 epoch")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    t = cfg["train"]
    epochs = cfg["smoke"]["epochs"] if args.smoke else t["epochs"]
    out_dir = resolve(cfg["paths"]["smoke_reports"] if args.smoke else cfg["paths"]["reports"])
    weights_path = out_dir / "smoke.pt" if args.smoke else resolve(cfg["paths"]["best_weights"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loaders, classes = make_loaders(cfg, smoke=args.smoke)
    model = build_model(len(classes), cfg["model"]["trainable_blocks"], cfg["model"]["pretrained"])
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"])
    optimizer = torch.optim.AdamW(
        param_groups(model, t["lr_head"], t["lr_last_block"]), weight_decay=t["weight_decay"]
    )
    # Cosine decay: big steps early, small refinements at the end, no extra hyperparameters.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    sizes = {k: len(v.dataset) for k, v in loaders.items()}
    print(f"device={device} classes={len(classes)} sizes={sizes}")

    history, best_val, start = [], -1.0, time.time()
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
            }
        )
        print(
            f"epoch {epoch}/{epochs} train_loss={tr_loss:.3f} train_acc={tr_acc:.3f} "
            f"val_loss={va_loss:.3f} val_acc={va_acc:.3f} ({(time.time() - start) / 60:.1f} min)",
            flush=True,
        )
        # Model selection uses validation only; the test set stays untouched until the end.
        if va_acc > best_val:
            best_val = va_acc
            torch.save(make_checkpoint(model, classes, t, epoch, va_acc), weights_path)

    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    logits, labels = predict_all(model, loaders["test"], device)
    metrics = compute_metrics(logits, labels, classes)
    metrics.update(
        {
            "best_epoch": checkpoint["epoch"],
            "best_val_acc": best_val,
            "epochs": epochs,
            "device": device,
            "train_minutes": round((time.time() - start) / 60, 1),
            "smoke": args.smoke,
            "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[
                :12
            ],
        }
    )
    write_reports(metrics, history, out_dir)
    print(f"test top1={metrics['top1']:.3f} top3={metrics['top3']:.3f} -> {out_dir}")


if __name__ == "__main__":
    main()
