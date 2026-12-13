# Nutrition Estimator

## Goal
Image -> dish class (Food-101 subset, 20-25 classes) -> nutrition lookup -> portion scaling -> Streamlit demo.
Student engineering project. Hard cap: 20h total. Prefer simple and explainable over clever.

## Stack
Python 3.12 in .venv, PyTorch + torchvision (EfficientNet-B0), pandas, scikit-learn, OpenCV, Streamlit.
Training runs on Colab/Kaggle GPU. This machine has NO GPU: develop and test on CPU only.
Local OS is native Windows (PowerShell). Avoid bash-only syntax in documented commands.

## Commands
- Create env: `py -3.12 -m venv .venv` then `.venv\Scripts\activate`
- Install: `pip install -r requirements.txt`
- Test: `pytest -q`
- Lint: `ruff check .` and `ruff format --check .`
- Smoke train (CPU, 2 classes, 20 imgs each, 1 epoch): `python -m src.train --config config.yaml --smoke`
- Train (Colab only): `python -m src.train --config config.yaml`
- Demo: `streamlit run app.py`

## Conventions
- All hyperparameters, class list and paths live in `config.yaml`. No magic numbers in code.
- Seed everything (random, numpy, torch, DataLoader workers) from config.
- Type hints and short docstrings on public functions. Comments explain WHY, since this repo is also a learning resource.
- One responsibility per file in `src/`. Each module has a test in `tests/`.
- Transfer learning only: freeze early layers, fine-tune head (lr 1e-3) + last block (lr 1e-4).
- Never commit raw datasets or files over 50 MB. Weights go in `models/` and are git-ignored.

## Rules
- Never invent metrics. Report only numbers found in `reports/metrics.json`.
- Nutrition values come only from `data/nutrition_table.csv`, sourced from USDA FoodData Central. If a value is missing or unverified, mark it TODO and flag it, do not guess.
- Train/val/test splits must be disjoint, enforced by a test.
- Before writing code for a new phase, state the plan in at most 10 lines and wait for approval.
- Flag any task that threatens the 20h budget before starting it.
- Never run `git push` without asking.
- After each phase: run tests and lint, update README progress checklist, log hours in `reports/time_log.md`, show diff summary, commit after approval.

## Definition of done (per phase)
Tests pass, lint passes, README updated, hours logged, diff reviewed, commit made.
