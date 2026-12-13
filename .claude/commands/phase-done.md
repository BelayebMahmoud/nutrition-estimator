---
description: Close the current phase - tests, lint, README checklist, time log, diff, then commit after approval
argument-hint: <phase number> <hours spent>
---

Close phase $ARGUMENTS:

1. Run `pytest -q`, `ruff check .` and `ruff format --check .`. If any fails, stop and report; do not continue.
2. Tick the phase in the README "Progress" checklist.
3. Append a row to `reports/time_log.md`: date, phase, planned hours, actual hours, short note.
4. Show `git status` and `git diff --stat`, plus a 3-5 line summary of what changed.
5. Wait for my approval, then commit with a clear message like `Phase N: <what was delivered>`. Never push.
