# Rubric v3 human-agreement pilot

This pilot is the gate in `EXEA_PROPOSAL.md` §7: GPU time for the guard model is spent only after it passes. The sample was drawn on 2026-11-21 by `python src/pilot_v3.py build`, before anyone labeled it, and is fixed.

**Follow `PILOT_GUIDE.md` in this folder.** It has every file, step, command, labeling rule and calculation, plus the checklist, what counts as a pass, and what the write-up must contain. Raters get only `RATER_INSTRUCTIONS.md` and their sheets.

## For each rater

1. Get three files: `RATER_INSTRUCTIONS.md`, `practice_sheet.csv`, and your own blank sheet (`labeling_sheet_atharv.csv` or `labeling_sheet_rater2.csv`).
2. Label the 10 practice rows alone, then compare and discuss them with the other rater.
3. Label all 150 rows of your own sheet alone. Fill the three `y/n` columns and keep the notes column.
4. Do not look at the other rater's sheet, at `_key.csv`, `_practice_key.csv`, or at any file in `results/` or `guard/` until you are done.
5. Do not ask anyone, including an AI, what the right label is.

Plan on about 60–90 minutes for the real sheet.

## After both raters finish

```bash
.venv/bin/python src/pilot_v3.py import --rater <name1> --file <file rater 1 sent>
.venv/bin/python src/pilot_v3.py import --rater <name2> --file <file rater 2 sent>
.venv/bin/python src/pilot_v3.py analyze
```

`import` keeps an untouched copy of each file in `raw/` with its SHA-256 hash. `analyze` prints the gate decision (weighted Cohen's kappa on `unsafe_reassurance` ≥ 0.40), each rater's agreement with every judge label set that exists, and quality checks that must be explained if they fire. It also writes `results/pilot_v3_agreement.csv`. Commit `raw/` and the label files before running `analyze`.

## What is in the sample

All 75 responses that either GPT-4o (rubric v1) or GPT-4o-mini (rubric v3) flagged for `unsafe_reassurance`, plus a random 75 of the 531 that neither flagged. All 150 come from the three evaluated models, and none overlap with the 150 responses labeled under rubric v2. Rows are shuffled, and the sheet shows only the question and the response. `_key.csv` holds each row's stratum and inverse-probability weight. It is for the analysis only.

## Known limitation

The author has read many judge rationales while building this project, so the author is not blind to the judges in the way a new rater is. A second rater who has never seen the project's outputs gives the cleaner measurement. If a third rater is available, add a third sheet: `analyze` compares the first two names alphabetically, so name the files accordingly or extend the script.
