---
description: Print the exact steps to run training on Colab and the files to bring back
---

Prepare the Colab training handoff:

1. Check that `git status` is clean and tests pass. If the latest commit is not pushed, tell me to push it myself (do not push).
2. Print the exact cells to run in `notebooks/train_colab.ipynb`: set runtime to T4 GPU, `git clone` the repo, `pip install -r requirements.txt`, download/subset the data, `python -m src.train --config config.yaml`, then evaluate.
3. List the files to bring back into this repo: `models/best.pt`, `reports/metrics.json`, `reports/confusion_matrix.png`, `reports/training_curves.png`, and the training log.
4. Remind me to record the GPU time in `reports/time_log.md`.
