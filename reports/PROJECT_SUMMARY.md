# AI-Powered Menu Nutrition Estimator: Project Summary

*Status as of 13 Dec 2026: all six phases are complete. The model is trained, the demo works, and the tests and lint pass. Every metric below comes from [`metrics.json`](metrics.json); every nutrition value comes from [`data/nutrition_table.csv`](../data/nutrition_table.csv) (USDA FoodData Central).*

## 1. The project in one paragraph

A user uploads a photo of a dish. A fine-tuned **EfficientNet-B0** (transfer learning from ImageNet) classifies it into one of **22 Food-101 classes**. The class looks up calories, protein, carbs and fat per 100 g in a **USDA FNDDS** table. A **portion factor** scales those values: small ×0.7, medium ×1.0 (the USDA typical serving), large ×1.5. The factor comes from an OpenCV **GrabCut** plate-fill heuristic, and the user can override it. A **Streamlit** app shows the dish, the confidence, the top-3 alternatives and a nutrition card. When confidence is below 50% it says **"not sure"** and asks the user to pick from the top-3.

**Business case.** Food delivery platforms and diet apps need nutrition labels for menu photos. The success metric is **top-3 accuracy**: the share of dishes where the right label is at most one click away, so no manual typing is needed.

## 2. Headline results (held-out test set: 2,200 images, 100 per class)

| Metric | Result |
| --- | --- |
| **Top-3 accuracy (business metric)** | **96.8%** |
| Top-1 accuracy | **88.9%** |
| Best validation top-1 (model selection) | 85.1% (epoch 7 of 8) |
| Training time | 62.7 min on a laptop CPU (no GPU) |

The planning targets were top-1 ≥ 75% and top-3 ≥ 90%. Both are exceeded.

Test accuracy is a little higher than validation accuracy. That is expected: the validation set has 50 images per class and the test set has 100, and the two come from different official Food-101 lists. The test set was used once, after the model was chosen.

## 3. Pipeline and design decisions

| Stage | What we did | Why |
| --- | --- | --- |
| Classes | 22 visually distinct dishes, for example pizza, sushi, ramen, falafel and ice cream (full list in `config.yaml`) | Fits the 20–25 class scope. Each class has a clear USDA match. |
| Data | 250 train / 50 val / 100 test images per class, sampled with seed 42 from the Hugging Face mirror of Food-101 | Train and val come from the official train list, test from the official test list, so they are disjoint by design. Downloading the subset took about 5 minutes; the full 5 GB archive would have taken more than 2 hours. |
| Leakage check | SHA-1 content hash over every image. **3 byte-identical duplicates** were found and replaced, one of them shared between train and test. | Food-101 stores some identical photos under different names. A file-name check cannot see this. The `data-checker` gate found it. |
| Model | EfficientNet-B0 with ImageNet weights. The first 7 stages are frozen; the last 2 stages and a new 22-class head are trained. | About 250 images per class is too few to train a CNN from scratch. The early layers' edge and texture features transfer well to food photos. |
| Optimisation | AdamW with two learning rates (head 1e-3, backbone 1e-4), cosine schedule, label smoothing 0.1, 8 epochs, batch size 32 | The new head learns fast, while the pretrained layers are only nudged. Label smoothing makes the model less over-confident, which keeps the "not sure" threshold meaningful. |
| Frozen BatchNorm | Frozen stages are kept in **eval mode** during training (`set_train_mode`) | The code review found that freezing the weights alone still lets BatchNorm statistics drift. The fix was made and tested before the final training run. |
| Augmentation | Random resized crop (60–100% of the area), horizontal flip, colour jitter 0.2; evaluation uses resize to 256 and a centre crop of 224 | Restaurant photos vary in framing and lighting. |
| Nutrition | Per 100 g and typical portion from **USDA FNDDS 2024-10-31**, one FDC ID per class. Every row cites its source. | Checked by a test and by an Atwater check: 4·protein + 4·carbs + 9·fat ≈ kcal for all 22 rows. |
| Portion | GrabCut on a centred rectangle estimates how much of the photo is food: < 30% is small, > 55% is large. The user can always override it. | Simple and explainable. Single photos have no depth, so the manual override is the reliable path. |

## 4. Analysis of the results

**Learning curves** ([`training_curves.png`](training_curves.png)). Validation accuracy rises quickly (79.4% after epoch 1) and levels off around 84–85% from epoch 4. Training accuracy keeps rising to 94.3%. This is **mild overfitting**: the gap is about 10 points and validation loss is flat, not rising. More epochs would not help; more data or stronger augmentation would. The best epoch is picked on validation (epoch 7), so the flat tail costs nothing.

**Per-class recall** (test set):

| Best | Recall | Worst | Recall |
| --- | --- | --- | --- |
| spaghetti bolognese | 0.98 | falafel | 0.77 |
| french fries | 0.98 | hummus | 0.78 |
| dumplings | 0.96 | tacos | 0.80 |
| pizza, ramen, guacamole | 0.95 | omelette | 0.81 |

**Most confused pairs** ([`confusion_matrix.png`](confusion_matrix.png)):

| True dish | Predicted as | Count (of 100) | Likely reason |
| --- | --- | --- | --- |
| falafel | hamburger | 6 | Falafel is often served in a bun or pita with salad |
| sushi | grilled salmon | 5 | Salmon nigiri and sashimi are salmon |
| chicken curry | pizza | 5 | Red-orange sauce with toppings |
| ice cream | waffles | 5 | Ice cream is often served on waffles |
| ice cream | donuts | 5 | Round, glazed desserts |

These errors are understandable, and the right dish is usually the second guess. That is why top-3 (96.8%) is much higher than top-1 (88.9%), and why the app's "pick from top-3" design fits the business case.

## 5. Demo check

- **CLI:** `python -m src.predict <photo>` was run on 4 held-out test photos (pizza, ramen, french fries, ice cream). Pizza, french fries and ice cream were classified correctly with 70–82% confidence. The hard ramen photo got 38% confidence, so the app correctly answered **"not sure"**, with ramen as its second guess.
- **Streamlit app:** we uploaded the ramen photo in the browser. The app showed the "not sure" warning and no nutrition until a dish was picked. After picking ramen, it showed a medium serving (GrabCut: food fills 39% of the photo) of **~245 g: 311 kcal**, 17.5 g protein, 34.2 g carbs, 11.2 g fat, with the USDA source cited. That matches 127 kcal/100 g × 2.45.
- **Limitation:** the plan asked for 5 of the student's own photos. Held-out test-set photos, never seen in training, were used as a stand-in. Testing with real restaurant photos is recommended before the presentation.

## 6. Quality assurance

| Check | Result |
| --- | --- |
| `pytest -q` | **37 tests pass**: disjoint splits, no duplicate images, balanced classes, nutrition sourcing, model freezing, frozen BatchNorm, checkpoint round-trip, metrics, portion, and the full prediction pipeline with the low-confidence path |
| `ruff check .` and `ruff format --check .` | Clean |
| `data-checker` subagent (pre-training gate) | First run **FAIL** (3 duplicates). After the content-hash fix: **PASS** |
| `code-reviewer` subagent | No critical issues. Fixed: frozen BatchNorm drift, EXIF rotation of phone photos, a pre-selected radio button that showed nutrition for an unconfirmed guess, GrabCut running when the portion is set manually, hard-coded augmentation values moved into `config.yaml`, and a checkpoint format shared between training and the app |
| Reproducibility | One seed (42) for Python, NumPy, PyTorch and the DataLoader workers. Every hyperparameter is in `config.yaml`, and its hash is stored in `metrics.json`. |

## 7. Limitations and honest caveats

1. **Nutrition is a dish average**, not a measurement of the plate in the photo. Recipes vary, for example how much oil or cheese is used.
2. **Some USDA "typical portions" are one piece**: falafel (28 g, one ball), chicken wings (70 g), dumplings (75 g). The app says that "medium = USDA typical serving". A plate of 5 falafel is underestimated unless the user picks "large".
3. **Caesar salad uses the USDA entry without dressing** (77 kcal/100 g), so a dressed salad is underestimated.
4. **The portion heuristic is coarse.** One photo has no depth or scale reference, and GrabCut can mistake a busy background for food. That is why manual override is always available.
5. **Closed set of 22 dishes.** A dish outside the list is forced into one of the 22 classes. A low confidence score and the "not sure" message are the only protection.
6. **Duplicate check is exact-match only.** Near-duplicates, such as the same photo resized, are not detected. Perceptual hashing would be the next step.
7. **Food-101 is web photos**, which are often well lit and centred. Real menu or phone photos may score lower.

## 8. Project management

| Principle | How it was applied |
| --- | --- |
| Fixed budget | 18 h planned in 6 phases with a 20 h hard cap. Actual hours per phase: [`time_log.md`](time_log.md) (filled in by the student). |
| Quality gates | Training was blocked until `data-checker` passed. It caught a real leakage problem, which was fixed before any training. |
| Risk-first | The data and nutrition sourcing were done first, where errors are cheap. A CPU smoke run (2 classes, about 10 s) proved the whole pipeline before the 1-hour training. |
| Re-planning | The full Food-101 download was too slow (>2 h), so we switched to a subset download (5 min). Local CPU training (about 1 h) replaced the planned Colab GPU session; Colab stays an option in `notebooks/train_colab.ipynb`. |
| Honesty rules | Metrics come only from `metrics.json`. Nutrition comes only from USDA with an FDC ID per row. A missing value is shown as TODO, never guessed. |

## 9. How to reproduce

See the [README](../README.md). In short: create the environment, run `python -m src.download --list`, `python -m src.subset`, `python -m src.download --images`, then `python -m src.train`, then `streamlit run app.py`.

**USDA source:** FoodData Central, FNDDS 2024-10-31 bulk CSV (fdc.nal.usda.gov/download-datasets).
