# AI-Powered Menu Nutrition Estimator: Project Summary

*Status as of 13 Dec 2026: Phase 0 (Setup) complete. Phases 1-5 not started.*

## 1. Project in one paragraph

A user uploads a photo of a dish. A fine-tuned **EfficientNet-B0** (transfer learning from ImageNet) classifies it into one of 20-25 **Food-101** classes. The predicted class looks up calories, protein, carbs and fat per 100 g in a **USDA-sourced** table. A **portion factor** (small 0.7×, medium 1.0×, large 1.5×) from an OpenCV GrabCut plate-fill heuristic, with a manual override, scales those values. A **Streamlit** app shows the dish, confidence, top-3 alternatives and a nutrition card, and says "not sure" when confidence is low.

**Business case.** Food delivery platforms and diet-tracking apps need nutrition labels. The success metric is **top-3 accuracy**: the share of dishes whose auto-filled label needs no manual correction.

## 2. Project management approach

| Principle | How it is applied |
| --- | --- |
| Fixed budget | 18h planned in 6 phases, 20h hard cap, 2h buffer. Actual hours are logged in `reports/time_log.md`. |
| Phase gates | Each phase starts with a plan of at most 10 lines that must be approved, and ends with tests, lint, a README checklist update, logged hours, a reviewed diff and a commit. |
| Quality gates | Phase 2 cannot start until the `data-checker` passes (no train/test leakage). Phase 5 cannot start until the demo works on 5 unseen photos. |
| Risk-first ordering | Leakage and nutrition-sourcing errors are caught in Phase 1, where they are cheap to fix, not in the report. |
| Honesty rules | Metrics come only from `reports/metrics.json`. Nutrition values come only from USDA FoodData Central; unverified values are marked TODO. |
| Division of labour | The AI assistant (Claude Code) writes and tests code on CPU. The student runs GPU training on Colab, reviews every diff and makes the model and business decisions. |

### Phase plan

| # | Phase | Hours | Deliverable | Acceptance check | Status |
| --- | --- | --- | --- | --- | --- |
| 0 | Setup | 1 | Repo, config, AI tooling, skeleton | `pytest` and `ruff` pass | **Done** |
| 1 | Data and nutrition table | 4 | `src/dataset.py`, `nutrition_table.csv` | Every class has a sourced row; splits are disjoint | Next |
| 2 | Model and training | 3 + 3 GPU | `models/best.pt`, `metrics.json`, curves | CPU smoke run passes; target top-1 ≥ 75%, top-3 ≥ 90% | |
| 3 | Portion and prediction | 2 | `estimate(image) -> dict` | Returns scaled nutrition; "not sure" when confidence is low | |
| 4 | Streamlit demo | 3 | `app.py` | Works on 5 unseen photos | |
| 5 | Evaluation and report | 2 | Report, slides | Every number traces to `metrics.json` | |

The accuracy targets are planning estimates, not results. They will be replaced by measured figures.

## 3. Phase 0: what was done and why

| Deliverable | Purpose |
| --- | --- |
| `config.yaml` | Single source of truth for seed, class list, image size 224, batch size 32, epochs, learning rates (1e-3 head, 1e-4 last block), smoke settings, confidence threshold and portion factors. There are no magic numbers in code, so every experiment can be reproduced. |
| `requirements.txt` | Pinned versions, so the local CPU environment and Colab install the same libraries. |
| `pyproject.toml` | Ruff (lint and format) and pytest settings. |
| `.gitignore` | Keeps raw images, weights (`*.pt`), the virtual environment and secrets out of Git. |
| `CLAUDE.md` | Project memory for the AI assistant: goal, commands, conventions and rules such as "never invent metrics". |
| `.claude/settings.json` | Lets safe commands (python, pytest, ruff, git add/commit) run without prompting. Blocks destructive commands, force-push and reading secrets. Auto-formats code after every edit. `git push` always asks first. |
| 3 skills | `train-eval`, `nutrition-table` and `report-writer`: standard procedures the assistant follows for training, nutrition data and report writing. |
| 2 subagents | `code-reviewer` looks for bugs, leakage, unseeded randomness and hardcoded paths. `data-checker` is the gate before training. |
| 3 commands | `/phase-done`, `/review` and `/colab-handoff` turn the repeated phase rituals into single commands. |
| `src/`, `tests/`, `README.md`, `reports/time_log.md` | Code skeleton, smoke tests, setup guide with a progress checklist, and the hours log. |

### Key technical decisions

1. **Python 3.12 instead of 3.10/3.11.** The machine's default Python is 3.15, which PyTorch doesn't support yet. 3.12 is installed and close to what Colab runs, so local and GPU environments behave the same.
2. **Native Windows support.** Commands are documented for PowerShell, and permission rules cover both Bash and PowerShell.
3. **Transfer learning, not training from scratch.** About 250 images per class is far too little to train a CNN from scratch. Freezing the early layers keeps the general visual features learned on ImageNet and trains only the parts specific to food.
4. **CPU smoke mode** (2 classes, 20 images each, 1 epoch). It proves the whole pipeline works on a laptop in minutes, so the single GPU session isn't wasted on a bug.
5. **Leakage prevention by design.** Splits are disjoint and checked by a test, the best model is picked on the validation set, and the test set is used once.

## 4. Verification results (Phase 0)

All checks were run on 13 Dec 2026 in the project's `.venv` (Python 3.12.10, CPU only).

| Check | Command | Result |
| --- | --- | --- |
| Unit tests | `pytest -q` | **2 passed** (package imports; `config.yaml` has all required sections) |
| Lint | `ruff check .` | **All checks passed** |
| Formatting | `ruff format --check .` | **Already formatted** |
| Deep learning stack | `import torch, torchvision` | torch 2.15.0+cpu, torchvision 0.29.2, CUDA not available (expected: no GPU locally) |
| Model builds | `efficientnet_b0()` | Builds on CPU, **5,288,548 parameters** |
| Auto-format hook | Edit a file with bad formatting | The hook reformatted `HOOK_PROBE=[1,2]` to `HOOK_PROBE = [1, 2]` automatically |
| Settings file | Parse `.claude/settings.json` | Valid JSON; hook command loaded |

**Acceptance criterion for Phase 0** ("`pytest -q` runs and `ruff` passes"): **met.**

The first Git commit is pending the student's git identity and approval of the diff.

## 5. Next steps

1. **Phase 1.** Choose 20-25 visually distinct Food-101 classes. Write the subset script and a dataset with stratified train/val/test splits plus a leakage test. Build `nutrition_table.csv` with USDA FoodData Central sources. Run `data-checker`.
2. **Before Phase 2.** Create the GitHub repo (private) so Colab can clone it.
3. **Budget watch.** The Food-101 download is about 5 GB, so it should run once, in the background, during Phase 1.
