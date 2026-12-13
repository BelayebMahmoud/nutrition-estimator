# AI-Powered Menu Nutrition Estimator

Upload a photo of a dish and get its name, confidence, top-3 alternatives, and an estimate of calories and macros scaled to the portion size.

**Pipeline:** EfficientNet-B0 (fine-tuned on a 20-25 class Food-101 subset) -> nutrition lookup per 100 g (USDA FoodData Central) -> portion factor (GrabCut plate-fill heuristic, manual override) -> Streamlit app.

**Business metric:** top-3 accuracy, the share of dishes where the auto-filled label needs no manual correction.

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

| Task | Command |
| --- | --- |
| Tests | `pytest -q` |
| Lint | `ruff check .` and `ruff format --check .` |
| Smoke train (CPU) | `python -m src.train --config config.yaml --smoke` |
| Train (Colab GPU) | `python -m src.train --config config.yaml` |
| Demo | `streamlit run app.py` |

## Progress

- [x] Phase 0: Setup (repo, Claude Code config, skeleton)
- [ ] Phase 1: Data subset and nutrition table
- [ ] Phase 2: Model and training (Colab)
- [ ] Phase 3: Portion heuristic and prediction pipeline
- [ ] Phase 4: Streamlit demo
- [ ] Phase 5: Evaluation, report and slides

Hours per phase are tracked in [reports/time_log.md](reports/time_log.md).

## Repository layout

```text
.claude/          Claude Code settings, skills, subagents, commands
config.yaml       all hyperparameters, class list and paths
data/             nutrition_table.csv (raw images are downloaded, never committed)
src/              dataset, model, train, evaluate, portion, predict
tests/            pytest suite
notebooks/        Colab training notebook
models/           weights (git-ignored)
reports/          metrics, figures, time log, report drafts
docs/             project plan
```
