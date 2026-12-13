---
name: train-eval
description: Standard way to train and evaluate the dish classifier. Use when writing or changing src/train.py or src/evaluate.py, running a smoke train, or producing metrics, confusion matrices or training curves.
---

# Train and evaluate

1. Read every setting from `config.yaml` (class list, image size, batch size, epochs, learning rates, seed, paths). Never hardcode a path or hyperparameter.
2. Seed `random`, `numpy` and `torch` from `config.yaml`, and seed DataLoader workers with a `worker_init_fn`.
3. Transfer learning only: EfficientNet-B0 with ImageNet weights, freeze early blocks, train the head (lr 1e-3) and the last block (lr 1e-4).
4. Pick the best checkpoint on the validation split only. The test split is touched once, at the end.
5. Always write these to `reports/`:
   - `metrics.json` with `top1`, `top3`, `per_class_recall` (dict by class), `num_test_images`, `config_hash`
   - `confusion_matrix.png`
   - `training_curves.png` (train/val loss and accuracy per epoch)
6. Weights go to `models/best.pt` (git-ignored).
7. Locally, only run `python -m src.train --config config.yaml --smoke` (CPU, 2 classes, 20 images each, 1 epoch). Full training runs on Colab.
8. Never quote a metric that is not in `reports/metrics.json`.
