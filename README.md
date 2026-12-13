# AI-Powered Menu Nutrition Estimator

Upload a photo of a dish and get its name, confidence, top-3 alternatives, and an estimate of calories and macros scaled to the portion size.

**Pipeline:** EfficientNet-B0 fine-tuned on 22 Food-101 classes -> nutrition per 100 g from USDA FoodData Central -> portion factor (GrabCut plate-fill heuristic, manual override) -> Streamlit app.

**Business metric:** top-3 accuracy, the share of dishes where the auto-filled label needs no manual correction (the right dish is one click away).

**Results (held-out test set, 2,200 images):** top-3 accuracy **96.8%**, top-1 **88.9%**. Details in [reports/PROJECT_SUMMARY.md](reports/PROJECT_SUMMARY.md) (all numbers come from `reports/metrics.json`).

## Quick start (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If `models/best.pt` is present, run the demo:

```powershell
streamlit run app.py
```

## Reproduce everything

| Step | Command | Time (this laptop, CPU) |
| --- | --- | --- |
| 1. List the 22 classes' images | `python -m src.download --list` | ~15 min |
| 2. Sample train/val/test (seeded) | `python -m src.subset` | seconds |
| 3. Download the 8,800 sampled images | `python -m src.download --images` | ~5 min |
| 4. Remove byte-identical duplicates | `python -m src.subset --dedupe`, then repeat step 3 | ~1 min |
| 5. Nutrition table from USDA FNDDS | `python -m src.nutrition` | seconds |
| 6. Smoke test (2 classes, 1 epoch) | `python -m src.train --smoke` | ~10 s |
| 7. Full training + test evaluation | `python -m src.train` | ~1 h (7.5 min/epoch) |
| 8. Predict one photo | `python -m src.predict photo.jpg` | ~1 s |

`data/splits.json`, `data/duplicates.json` and `data/nutrition_table.csv` are committed, so steps 2, 4 and 5 are only needed to rebuild them. Step 5 needs the USDA FNDDS 2024-10-31 CSV extracted into `data/raw/usda/` (link in the summary). A GPU alternative for step 7 is `notebooks/train_colab.ipynb`.

Quality checks: `pytest -q`, `ruff check .`, `ruff format --check .`

## Progress

- [x] Phase 0: Setup (repo, Claude Code config, skeleton)
- [x] Phase 1: Data subset and nutrition table (data-checker gate passed)
- [x] Phase 2: Model and training
- [x] Phase 3: Portion heuristic and prediction pipeline
- [x] Phase 4: Streamlit demo
- [x] Phase 5: Evaluation report

Hours per phase: [reports/time_log.md](reports/time_log.md).

## Repository layout

```text
.claude/          Claude Code settings, skills, subagents, commands
config.yaml       every hyperparameter, class list, path and USDA FDC ID
data/             splits.json, duplicates.json, nutrition_table.csv (images are downloaded)
src/              download, subset, dataset, model, train, evaluate, nutrition, portion, predict
app.py            Streamlit demo
tests/            pytest suite (leakage, nutrition, model, metrics, portion, pipeline)
notebooks/        optional Colab GPU training notebook
models/           best.pt (git-ignored)
reports/          metrics.json, figures, training log, time log, project summary
docs/             approved project plan
```
