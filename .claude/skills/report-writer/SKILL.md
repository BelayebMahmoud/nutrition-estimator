---
name: report-writer
description: Draft the evaluation report from real artifacts. Use when writing or updating the project report, results section or business-case text.
---

# Report writer

1. Take numbers only from `reports/metrics.json` (and `reports/time_log.md` for hours). Quote the file for each number.
2. Sections: Problem, Data, Method, Results, Limits, Business case.
3. Results must include top-1, top-3 (the business metric: share of dishes needing no manual correction), per-class recall, and the 5 most confused class pairs from the confusion matrix.
4. Limits must state honestly: portion heuristic reliability, Food-101 photo bias vs real user photos, nutrition values are per-class averages.
5. End with a list titled "Unsupported claims": every sentence that is not backed by a measured number or a cited source.
6. Write drafts to `reports/report_draft.md`. Never invent a metric or a citation.
