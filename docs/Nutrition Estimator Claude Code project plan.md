# Nutrition Estimator: Claude Code project plan

Dec 13, 2026 · @Mahmoud

Claude Code writes, tests and documents the whole codebase on your laptop, while Colab or Kaggle provides the GPU for the single training run, all inside a 17-20h budget.

## Overview

The project is an image-to-nutrition pipeline: a fine-tuned EfficientNet-B0 classifies a dish from a 20-25 class Food-101 subset, a CSV lookup returns calories and macros, a portion heuristic scales them, and a Streamlit app shows the result.

| Item | Decision |
| --- | --- |
| Budget | 17h planned, 20h hard cap |
| Model | EfficientNet-B0 (torchvision), transfer learning |
| Data | Food-101 subset, 20-25 classes, about 250 images per class |
| Training compute | Free Colab or Kaggle T4 GPU |
| Development environment | Claude Code in a local Git repo |
| Deliverables | Code repo, trained weights, Streamlit demo, evaluation report, business-case slides |

**Division of labor.** Claude Code writes code, runs CPU smoke tests, keeps the README and report drafts current, and commits to Git. You run the GPU training, review every diff, and decide model and business choices. Claude Code cannot reach a GPU from your laptop, so training results come back to it as files (metrics JSON, confusion matrix PNG, training log).

## Stack and environment

Two environments split the work: a local machine for Claude Code and the demo, and a free cloud GPU for one training run.

| Layer | Choice | Notes |
| --- | --- | --- |
| Local OS | Windows (WSL2), macOS or Linux | Claude Code runs in a terminal; on Windows, WSL2 is the smoother path |
| Python | 3.10 or 3.11, in a `venv` | Pin versions in `requirements.txt` |
| Claude Code | Latest CLI, logged in to your Claude account | Needs Node.js only if you install via npm |
| Git and GitHub | Git, a private repo, optionally the `gh` CLI | Repo is the bridge between laptop and Colab |
| Deep learning | `torch`, `torchvision` | CPU wheels locally, GPU wheels preinstalled on Colab |
| Data and metrics | `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn` | Confusion matrix, top-1 and top-3 accuracy |
| Portion heuristic | `opencv-python`, `Pillow` | GrabCut plate-fill ratio, manual override as fallback |
| Explainability (optional) | `grad-cam` | +1h, strengthens the trust argument |
| Demo | `streamlit` (or `gradio`) | Pick one, do not build both |
| Quality | `pytest`, `ruff` | Lets Claude Code verify its own work |
| Training GPU | Colab or Kaggle T4 | 10-20 min per run on the subset |
| Dataset | Food-101 via `torchvision.datasets.Food101` | Subset it with a script, never commit raw images |

**Repository layout.**

```text
nutrition-estimator/
├── CLAUDE.md                # project memory for Claude Code
├── .claude/
│   ├── settings.json        # permissions and hooks
│   ├── skills/              # project skills
│   ├── agents/              # subagents
│   └── commands/            # slash commands
├── .mcp.json                # project-scoped MCP servers (optional)
├── config.yaml              # classes, image size, epochs, lr, seed
├── data/nutrition_table.csv # class, kcal, protein, carbs, fat per 100g, avg_portion_g
├── src/                     # dataset.py, model.py, train.py, evaluate.py, portion.py, predict.py
├── notebooks/train_colab.ipynb
├── app.py                   # Streamlit demo
├── tests/
├── models/                  # weights, git-ignored or stored with Git LFS
├── reports/                 # metrics, figures, report and slides drafts
├── requirements.txt
└── README.md
```

**Train-on-Colab loop.** Claude Code pushes to GitHub, the Colab notebook does `git clone` and `pip install -r requirements.txt`, runs `python -m src.train --config config.yaml`, then saves `models/best.pt` and `reports/metrics.json` to Drive or downloads them. You copy the files back into the repo and tell Claude Code to continue from there.

## Claude Code configuration

Three files control how Claude Code behaves in this repo: `CLAUDE.md` (what it must know), `.claude/settings.json` (what it may do), and hooks (what runs automatically).

### 1. CLAUDE.md (project memory)

Create it at the repo root, keep it under about 100 lines, and edit it as the project evolves. Run `/init` once to get a draft, then replace it with this:

```markdown
# Nutrition Estimator

## Goal
Image -> dish class (Food-101 subset, 20-25 classes) -> nutrition lookup -> portion scaling -> Streamlit demo.
Student engineering project. Hard cap: 20h total. Prefer simple and explainable over clever.

## Stack
Python 3.10/3.11, PyTorch + torchvision (EfficientNet-B0), pandas, scikit-learn, OpenCV, Streamlit.
Training runs on Colab/Kaggle GPU. This machine has NO GPU: develop and test on CPU only.

## Commands
- Install: `pip install -r requirements.txt`
- Test: `pytest -q`
- Lint: `ruff check . && ruff format --check .`
- Smoke train (CPU, 2 classes, 1 epoch): `python -m src.train --config config.yaml --smoke`
- Train (Colab only): `python -m src.train --config config.yaml`
- Demo: `streamlit run app.py`

## Conventions
- All hyperparameters, class list and paths live in `config.yaml`. No magic numbers in code.
- Seed everything (random, numpy, torch) from config.
- Type hints and short docstrings on public functions. Comments explain WHY, since this repo is also a learning resource.
- One responsibility per file in `src/`. Each module has a test in `tests/`.
- Never commit raw datasets or files over 50 MB. Weights go in `models/` and are git-ignored.

## Rules
- Never invent metrics. Report only numbers found in `reports/metrics.json`.
- Nutrition values come only from `data/nutrition_table.csv`. If a value is missing, flag it, do not guess.
- Before writing code for a new phase, state the plan in 5 lines and wait for approval.
- After each phase: run tests, update README progress checklist, commit with a clear message.
- Track hours spent per phase in `reports/time_log.md`.

## Definition of done (per phase)
Tests pass, lint passes, README updated, commit made, hours logged.
```

### 2. .claude/settings.json (permissions and hooks)

This keeps Claude Code fast on safe commands and blocked on risky ones. Commit it so the setup is reproducible.

```json
{
  "permissions": {
    "allow": [
      "Bash(python:*)",
      "Bash(pip install:*)",
      "Bash(pytest:*)",
      "Bash(ruff:*)",
      "Bash(streamlit:*)",
      "Bash(git status)",
      "Bash(git diff:*)",
      "Bash(git add:*)",
      "Bash(git commit:*)",
      "Bash(git log:*)"
    ],
    "deny": [
      "Bash(rm -rf:*)",
      "Bash(git push --force:*)",
      "Read(.env)",
      "Read(**/*.key)"
    ]
  },
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [
          { "type": "command", "command": "ruff format . --quiet || true" }
        ]
      }
    ]
  }
}
```

`git push` stays out of the allow list on purpose, so Claude Code asks before anything leaves your machine.

### 3. Working modes and session habits

| Habit | Why |
| --- | --- |
| Start each phase in **plan mode** (Shift+Tab to cycle modes) | You approve the approach before any file changes |
| `/clear` between phases | Keeps context clean and cheap; `CLAUDE.md` reloads automatically |
| `/compact` if a phase runs long | Summarizes history without losing the thread |
| Review `git diff` before each commit | You must be able to explain every line in your defense |
| Add a rule to `CLAUDE.md` whenever Claude Code repeats a mistake | Turns one-off corrections into permanent behavior |
| Keep `.gitignore` for `data/raw/`, `models/*.pt`, `.venv/`, `.env` | Prevents huge or secret files in Git |

## Skills, subagents and slash commands

Three small project extensions save repeated prompting; create only these, since more setup than that eats the 20h budget.

### Project skills (.claude/skills/)

Each skill is a folder with a `SKILL.md` (frontmatter with `name` and `description`, then instructions). Claude Code loads one automatically when the task matches its description.

| Skill | Purpose | Key instructions inside SKILL.md |
| --- | --- | --- |
| `train-eval` | Standard way to train and evaluate | Read `config.yaml`, never hardcode paths, always save `metrics.json` (top-1, top-3, per-class recall), confusion matrix PNG, and a training-curve PNG to `reports/` |
| `nutrition-table` | Build and validate the nutrition CSV | Columns `class, kcal_per_100g, protein_g, carbs_g, fat_g, avg_portion_g, source`; every row needs a USDA FoodData Central source; fail validation on missing or non-numeric values |
| `report-writer` | Draft the report from real artifacts | Pull numbers only from `reports/metrics.json`; sections: problem, data, method, results, limits, business case; flag every unsupported claim |

### Subagents (.claude/agents/)

A subagent is a markdown file with frontmatter (`name`, `description`, `tools`) and a system prompt. It works in its own context and returns only a summary.

| Subagent | Role | Tools |
| --- | --- | --- |
| `code-reviewer` | Reviews the latest diff for bugs, data leakage (test images in training), unseeded randomness, hardcoded paths | Read, Grep, Glob, Bash (read-only commands) |
| `data-checker` | Verifies class balance, train/val/test separation, corrupt images, and that every class has a nutrition row | Read, Bash |

The `data-checker` matters most: a train/test leak is the classic way a student project reports a suspiciously high accuracy.

### Slash commands (.claude/commands/)

Each is a markdown file; the filename becomes the command.

| Command | What it runs |
| --- | --- |
| `/phase-done` | Run `pytest` and `ruff`, update the README checklist, append hours to `reports/time_log.md`, then commit |
| `/review` | Call the `code-reviewer` subagent on `git diff` and summarize findings by severity |
| `/colab-handoff` | Print the exact Git and Colab steps to run training, and list the files to bring back |

### Claude.ai skills for deliverables

When you move the finished results into documents, these built-in skills apply in the Claude app (not in the Claude Code terminal):

| Deliverable | Skill |
| --- | --- |
| Final report as an editable doc, exportable to Word or PDF | Docs |
| Defense or business-case deck | Slides (or `pptx` if you need a .pptx file) |
| Results and nutrition tables | Sheets (or `xlsx`) |
| Reading uploaded logs, PDFs, CSVs | `file-reading` |

## Connectors and MCP servers

Only GitHub is needed; everything else is optional, and each extra server adds setup time and context cost.

| Connector | Need | What it does here | How to set up |
| --- | --- | --- | --- |
| Git + `gh` CLI | Required | Commits, branches, pushing the repo that Colab clones | `git init`, `gh auth login`, `gh repo create nutrition-estimator --private` |
| GitHub MCP server | Optional | Lets Claude Code open issues and PRs as milestones | `claude mcp add` with the GitHub server and a fine-grained token limited to this one repo |
| Google Drive | Optional | Colab reads the dataset subset and writes weights and metrics back | Mount Drive in Colab; no Claude Code connector needed |
| Kaggle API | Optional | Download datasets or run training as a Kaggle notebook from the CLI | `pip install kaggle`, token in `~/.kaggle/kaggle.json`, never in the repo |
| Web search / fetch | Recommended | Verify USDA nutrition values, research competitors and calorie-disclosure rules for the business case | Built into Claude Code, no setup |
| Weights & Biases or TensorBoard | Optional | Training curves for the report | `pip install tensorboard`, log to `runs/` |

**MCP configuration.** Project-scoped servers live in `.mcp.json` at the repo root, so the setup travels with the code. Add servers with `claude mcp add` rather than hand-editing, and check them with `/mcp` inside a session.

**Do not connect.** Browser automation, computer use, e-commerce or database connectors add nothing to this project and widen what Claude Code can touch.

**Secrets.** Keep tokens in environment variables or a git-ignored `.env`. The `deny` rule in `settings.json` already blocks Claude Code from reading `.env`.

**Open point.** MCP server names and install commands change between releases, so confirm the current syntax with `claude mcp --help` or the official Claude Code docs before running them.

## Phase plan

Six phases total 18h, leaving a 2h buffer under the 20h cap; each phase ends with a testable acceptance check.

| # | Phase | Hours | Who runs it | Deliverable | Acceptance check |
| --- | --- | --- | --- | --- | --- |
| 0 | Setup: repo, `CLAUDE.md`, settings, skills, `.gitignore`, `requirements.txt` | 1 | You + Claude Code | Clean repo, first commit | `pytest -q` runs (even with 0 tests) and `ruff` passes |
| 1 | Data and nutrition table: subset script, dataset class, `nutrition_table.csv`, `data-checker` run | 4 | Claude Code, you review values | `src/dataset.py`, validated CSV | Every class has a sourced nutrition row; no train/test overlap |
| 2 | Model and training: `model.py`, `train.py`, `--smoke` mode, Colab notebook | 3 (code) + 3 (GPU runs) | Claude Code writes, you train | `models/best.pt`, `reports/metrics.json`, curves | Smoke run passes on CPU; top-1 at least 75% and top-3 at least 90% on the held-out split, otherwise iterate once |
| 3 | Portion heuristic and prediction pipeline: `portion.py`, `predict.py` | 2 | Claude Code | Function `estimate(image) -> dict` | Returns dish, confidence, top-3, kcal and macros scaled by portion; low-confidence case returns "not sure" |
| 4 | Streamlit demo: upload, nutrition card, portion override, top-3 fallback, optional Grad-CAM | 3 | Claude Code | `app.py` | Works end to end on 5 unseen photos you took yourself |
| 5 | Evaluation, report and business slides | 2 | You + Claude app (Docs, Slides) | Report, deck, README with screenshots | Every number in the report traces to `reports/metrics.json` |

**Gates.** Do not start phase 2 until the `data-checker` passes, and do not start phase 5 until the demo works on unseen photos. Both gates exist because errors found late cost far more than the hour they take to prevent.

**Time tracking.** Log actual hours per phase in `reports/time_log.md`; the 20h cap is only real if you measure it. If phase 2 overruns, cut Grad-CAM and class count before cutting evaluation.

**Accuracy targets.** The 75% and 90% thresholds are planning estimates for a 20-25 class subset with transfer learning, not guarantees. Replace them with the figures you actually measure.

## Starter prompt for Claude Code

Open a terminal in an empty folder, run `git init`, start `claude`, press Shift+Tab to enter plan mode, and paste the prompt below. It sets the role, context, constraints, phases and working rules in one message, then asks for a plan before any code.

```text
You are a senior deep learning engineer and mentor helping me build a student
engineering project. I must understand and be able to defend every line, so
explain decisions briefly and keep the code simple.

# PROJECT
AI-Powered Menu Nutrition Estimator. A user uploads a photo of a dish. The system:
1. classifies the dish with a fine-tuned EfficientNet-B0 (torchvision, ImageNet
   weights) on a Food-101 subset of 20-25 popular classes (about 250 train
   images per class),
2. looks up calories, protein, carbs and fat per 100 g in data/nutrition_table.csv,
3. scales the values with a portion factor (small 0.7x, medium 1.0x, large 1.5x)
   from a plate-fill heuristic (OpenCV GrabCut) with a manual override,
4. shows the result in a Streamlit app: dish name, confidence, top-3 predictions,
   nutrition card, and a "not sure" message when confidence is low.
Optional if time remains: Grad-CAM overlay.

# BUSINESS CONTEXT
Target users are food delivery platforms and diet-tracking apps that need
automatic nutrition labels. Success metric for the business case: share of dishes
whose correct class is in the top-3, because that is how often the auto-fill needs
no manual correction.

# CONSTRAINTS
- Total budget 20 hours; plan is 18h across 6 phases (see below). Flag any task
  that threatens the budget before starting it.
- This machine has no GPU. Develop and test on CPU with a tiny smoke mode
  (2 classes, 20 images each, 1 epoch). Real training runs on Colab/Kaggle T4.
- Transfer learning only: freeze early layers, fine-tune head + last block.
  No training from scratch, no hyperparameter search beyond one learning-rate
  and one epoch-count comparison.
- Everything configurable lives in config.yaml: class list, image size 224,
  batch size 32, epochs 5-10, lr 1e-3 head / 1e-4 last block, seed.
- Never invent metrics or nutrition values. Metrics come from
  reports/metrics.json written by the training script. Nutrition values come from
  USDA FoodData Central; if you cannot verify a value, mark it TODO and tell me.
- Prevent data leakage: train/val/test splits must be disjoint and checked by a test.
- Do not commit datasets or weights. Do not run git push without asking me.

# PHASES (hours)
0 Setup (1h): CLAUDE.md, .claude/settings.json, skills, subagents, commands,
  .gitignore, requirements.txt, README with progress checklist.
1 Data and nutrition table (4h): subset script, dataset.py, nutrition_table.csv,
  data-checker.
2 Model and training (3h code + 3h GPU runs): model.py, train.py with --smoke,
  evaluate.py (top-1, top-3, per-class recall, confusion matrix PNG),
  notebooks/train_colab.ipynb.
3 Portion + prediction pipeline (2h): portion.py, predict.py.
4 Streamlit demo (3h): app.py.
5 Evaluation, report, slides (2h): drafts based only on real artifacts.

# FOLDER STRUCTURE
CLAUDE.md, .claude/{settings.json,skills,agents,commands}, config.yaml,
data/nutrition_table.csv, src/, tests/, notebooks/, models/, reports/, app.py,
requirements.txt, README.md.

# WORKING RULES
- Work one phase at a time. At the start of each phase, give me a plan of at most
  10 lines and wait for my approval.
- Write pytest tests for each module. Run tests and ruff before saying a phase
  is done.
- Comment WHY, not WHAT. Use type hints and short docstrings.
- At the end of each phase: update the README checklist, append hours to
  reports/time_log.md, show me the git diff summary, and commit after I approve.
- If something is ambiguous, ask me at most 3 questions, then proceed with your
  best assumption and state it.

# FIRST TASK (planning only, do not create files yet)
1. Restate the project in 5 lines to confirm you understood it.
2. List the assumptions and open questions you have (max 5).
3. Propose the full contents of CLAUDE.md and .claude/settings.json for this project.
4. Propose the three skills (train-eval, nutrition-table, report-writer), two
   subagents (code-reviewer, data-checker) and three commands (/phase-done,
   /review, /colab-handoff) as a table: name, purpose, 1-line description.
5. Give a detailed plan for Phase 0 only, with a time estimate.
Then stop and wait for my approval.
```

**Why this prompt works.** It states the goal, the business metric, hard limits (budget, no GPU, no leakage), the phase list, and a stop-and-approve loop. Starting in plan mode with a planning-only first task means nothing is written until you have read and agreed with the approach.

## Follow-up prompts, risks and troubleshooting

Use these short prompts after approving each phase plan; run `/clear` first so each phase starts with clean context.

| Phase | Prompt |
| --- | --- |
| 0 | `Approved. Execute Phase 0 exactly as planned. Create all config files, run /init-style checks, make the first commit, and show me the tree.` |
| 1 | `Start Phase 1. Write the subset script for these classes: <list 20-25 classes>. Build dataset.py with stratified train/val/test splits and a leakage test. Draft nutrition_table.csv with USDA sources and mark anything unverified as TODO. Then run the data-checker subagent.` |
| 2 | `Start Phase 2. Write model.py, train.py (with --smoke), evaluate.py and notebooks/train_colab.ipynb. Run the smoke test on CPU and the unit tests. Then run /colab-handoff.` |
| 2b | `Here are the results from Colab (reports/metrics.json, confusion matrix, training log). Analyze the 5 most confused class pairs, tell me whether this is overfitting or underfitting from the curves, and propose at most 2 changes. Do not change code until I approve.` |
| 3 | `Start Phase 3. Implement portion.py (GrabCut plate-fill ratio to small/medium/large) and predict.py with a confidence threshold. Test on 5 photos in tests/fixtures/. Explain where the heuristic fails.` |
| 4 | `Start Phase 4. Build app.py in Streamlit: upload, prediction, top-3, nutrition card, portion override, low-confidence message. Keep it under 150 lines.` |
| 5 | `Run the report-writer skill. Draft the evaluation section using only reports/metrics.json. List every claim you could not support with a measured number.` |

### Risks and fallbacks

| Risk | Likelihood | Fallback |
| --- | --- | --- |
| Training overruns 20h budget | Medium | Cut classes to 15, drop Grad-CAM, reduce epochs to 5 |
| Accuracy below target | Medium | Unfreeze one more block, add augmentation, check for similar classes (for example two pasta dishes) and merge them |
| GrabCut portion heuristic is unreliable | High | Keep it as a suggestion and default to the manual selector; state this honestly in the report |
| Nutrition values wrong or inconsistent | Medium | Verify each row against USDA, keep a `source` column, state per-100g and average portion assumptions |
| Claude Code writes code you cannot explain | Medium | Ask for a walkthrough after each module and review every diff before committing |
| Context grows and quality drops | Medium | `/clear` between phases, keep `CLAUDE.md` current, use `/compact` mid-phase |
| Secrets or large files committed | Low | `.gitignore` and `deny` rules from the setup; run `git status` before every commit |

### Troubleshooting

- **Claude Code ignores a rule.** Move it into `CLAUDE.md` under Rules in imperative form, and restate it in your next prompt once.
- **Permission prompts slow you down.** Add the specific safe command to the `allow` list in `.claude/settings.json`; do not turn permissions off.
- **Colab cannot clone the repo.** Use a private repo with a read-only token, or make the repo public temporarily, or upload a zip.
- **Out-of-memory on Colab.** Lower batch size to 16 in `config.yaml`; do not change code.
- **Results differ between runs.** Confirm the seed is read from `config.yaml` and applied to Python, NumPy and PyTorch, with DataLoader workers seeded.
