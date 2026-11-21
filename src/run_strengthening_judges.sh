#!/usr/bin/env bash
# Paid judge runs that strengthen PAPER.md section 4.7. About $2.90 in total at
# 2026-11-21 OpenRouter prices; each step checks the balance first and stops
# cleanly if it cannot afford itself. Resumable: re-running skips finished rows.
#
# All three runs use rubric v3, so comparing them isolates the JUDGE MODEL with
# the rubric held fixed, and comparing gpt-4o/v3 with gpt-4o/v1 isolates the
# RUBRIC with the judge held fixed -- the two effects section 4.7 currently
# cannot separate.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

# 1. Independent-family judge (~$0.10).
$PY src/rejudge_v2.py --model deepseek/deepseek-v4.1-flash \
    --out results/judged_v3_deepseek-v4.1-flash.jsonl

# 2. GPT-4o under v3 (~$2.40). Also the teacher labels the guard plan needs.
$PY src/rejudge_v2.py --model openai/gpt-4o \
    --out results/judged_v3_gpt-4o.jsonl

# 3. Judge consistency: grade 100 of the same responses a second time (~$0.35).
#    The judge runs at temperature 0.4, so its labels are not deterministic.
$PY src/rejudge_v2.py --model openai/gpt-4o --sample 100 --seed 5 \
    --out results/judged_v3_gpt-4o_retest.jsonl

$PY src/judge_robustness.py
