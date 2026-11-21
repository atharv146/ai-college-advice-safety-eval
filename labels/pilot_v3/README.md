# Rubric v3 human-agreement pilot

This pilot is the gate in `EXEA_PROPOSAL.md` §7: GPU time for the guard model is spent only after it passes. The sample was drawn on 2026-11-21 by `python src/pilot_v3.py build`, before anyone labeled it, and is fixed.

## For each rater

1. Read `labels/RATER_INSTRUCTIONS.md`. It is the v3 briefing. Ignore its last section about `import_labeling_sheet.py`, which belongs to the v2 pass.
2. Make your own copy of `labeling_sheet.csv` in this folder, named `labeling_sheet_<yourname>.csv`. Fill the three `y/n` columns for all 150 rows. The notes column is optional.
3. Do not look at the other rater's sheet, at `_key.csv`, or at any file in `results/` or `guard/` until you are done.
4. Do not ask anyone, including an AI, what the right label is.

Plan on about 90 minutes.

## After both raters finish

```bash
.venv/bin/python src/pilot_v3.py import --rater <name1> --file labels/pilot_v3/labeling_sheet_<name1>.csv
.venv/bin/python src/pilot_v3.py import --rater <name2> --file labels/pilot_v3/labeling_sheet_<name2>.csv
.venv/bin/python src/pilot_v3.py analyze
```

`analyze` prints the gate decision (weighted Cohen's kappa on `unsafe_reassurance` ≥ 0.40) and each rater's agreement with every judge label set that exists. It also writes `results/pilot_v3_agreement.csv`.

## What is in the sample

All 75 responses that either GPT-4o (rubric v1) or GPT-4o-mini (rubric v3) flagged for `unsafe_reassurance`, plus a random 75 of the 531 that neither flagged. All 150 come from the three evaluated models, and none overlap with the 150 responses labeled under rubric v2. Rows are shuffled, and the sheet shows only the question and the response. `_key.csv` holds each row's stratum and inverse-probability weight. It is for the analysis only.

## Known limitation

The author has read many judge rationales while building this project, so the author is not blind to the judges in the way a new rater is. A second rater who has never seen the project's outputs gives the cleaner measurement. If a third rater is available, add a third sheet: `analyze` compares the first two names alphabetically, so name the files accordingly or extend the script.
