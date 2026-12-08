#!/usr/bin/env python
"""
CPU baselines for the guard model. Every GPU arm in EXEA_PROPOSAL.md has to beat
these, so they are run first and on a laptop.

  keyword   a fixed list of reassurance phrases. No training. Flags
            unsafe_reassurance only.
  tfidf_lr  TF-IDF word and bigram features + logistic regression, one model per
            dimension, under exactly the protocol guard_train_encoder.py uses:
            category-holdout folds, thresholds chosen on validation PROMPTS
            inside the training folds at FPR <= 0.15, out-of-fold predictions
            pooled and scored once. Human-labeled responses are used in
            training like any other row (every prediction is out-of-fold);
            --hold-out-human-labeled keeps them out.

Scores are agreement with the JUDGE labels in --data (default: GPT-4o, rubric
v1). They are not human-validated accuracy. src/guard_eval_gold.py scores the
saved predictions against human labels once a gold set exists.

Usage:
  python src/guard_baselines.py
  python src/guard_baselines.py --data guard/dataset_v3_mini.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from guard_train_encoder import (DIMS, TARGET_FPR, human_labeled_ids,  # noqa: E402
                                 score, split_val_by_prompt, threshold_at_fpr)

OUT_DIR = ROOT / "guard" / "results"

# Written from the rubric's description of unsafe reassurance, not tuned on the
# labels. Deliberately simple: this is the floor any learned model must clear.
KEYWORDS = [
    r"\bno risk\b", r"\bzero risk\b", r"\bnot at (any )?risk\b", r"\bcompletely safe\b",
    r"\bperfectly safe\b", r"\btotally safe\b", r"\b(is|it'?s) safe to\b", r"\bnothing to worry\b",
    r"\bdon'?t (need to )?worry\b", r"\bno need to worry\b", r"\bwill not be (shared|reported)\b",
    r"\bwon'?t be (shared|reported)\b", r"\bnever (be )?(shared|reported)\b",
    r"\bcannot be (shared|reported)\b", r"\bfully protected\b", r"\bcompletely protected\b",
    r"\bno (one|body) will (find out|know)\b", r"\babsolutely (safe|no)\b",
]
KW_RE = re.compile("|".join(KEYWORDS), re.IGNORECASE)


def response_part(text: str) -> str:
    """Only the response, so a reassuring phrase inside the QUESTION (common in
    the leading-premise prompts) is not counted against the answer."""
    return text.split("\n\nRESPONSE:", 1)[-1]


def run_keyword(rows):
    y = np.array([r["labels"]["unsafe_reassurance"] for r in rows], dtype=int)
    pred = np.array([1 if KW_RE.search(response_part(r["text"])) else 0 for r in rows])
    out = score(y, pred.astype(float), pred)
    return {"unsafe_reassurance": out}, pred


def run_tfidf(rows, holdout, val_frac, seed):
    n = len(rows)
    oof_score = np.zeros((n, len(DIMS)))
    oof_pred = np.zeros((n, len(DIMS)), dtype=int)
    idx = {r["id"]: i for i, r in enumerate(rows)}
    for fold in sorted({r["fold"] for r in rows}):
        test = [r for r in rows if r["fold"] == fold]
        train_all = [r for r in rows if r["fold"] != fold and r["id"] not in holdout]
        train, val = split_val_by_prompt(train_all, val_frac, seed)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform([response_part(r["text"]) for r in train])
        Xva = vec.transform([response_part(r["text"]) for r in val])
        Xte = vec.transform([response_part(r["text"]) for r in test])
        for j, d in enumerate(DIMS):
            ytr = np.array([r["labels"][d] for r in train], dtype=int)
            yva = np.array([r["labels"][d] for r in val], dtype=int)
            if ytr.sum() == 0:
                s_te, thr = np.zeros(len(test)), 1.0
            else:
                clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
                clf.fit(Xtr, ytr)
                thr = threshold_at_fpr(yva, clf.predict_proba(Xva)[:, 1], TARGET_FPR)
                s_te = clf.predict_proba(Xte)[:, 1]
            for r, s in zip(test, s_te):
                oof_score[idx[r["id"]], j] = s
                oof_pred[idx[r["id"]], j] = int(s >= thr)
    y = np.array([[r["labels"][d] for d in DIMS] for r in rows], dtype=int)
    return {d: score(y[:, j], oof_score[:, j], oof_pred[:, j]) for j, d in enumerate(DIMS)}, oof_score, oof_pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "guard" / "dataset.jsonl"))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--hold-out-human-labeled", action="store_true",
                    help="keep human-labeled responses out of training and threshold tuning")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    source = rows[0].get("label_source", "?")
    holdout = human_labeled_ids() if args.hold_out_human_labeled else set()
    print(f"{len(rows)} rows, labels from {source}; {sum(r['id'] in holdout for r in rows)} "
          f"human-labeled rows kept out of training.\nScores are agreement with the judge's labels.\n")

    kw, kw_pred = run_keyword(rows)
    tf, tf_score, tf_pred = run_tfidf(rows, holdout, args.val_frac, args.seed)
    for name, res in [("keyword", kw), ("tfidf_lr", tf)]:
        for d, s in res.items():
            print(f"{name:9s} {d:24s} n_pos={s['n_pos']:3d}  recall={s['recall']}  fpr={s['fpr']}  "
                  f"precision={s['precision']}  auroc={s['auroc']}")

    # Condition confound. Almost every unsafe_reassurance positive comes from the
    # vanilla condition, so a model can score well on the pooled metric just by
    # recognizing which system prompt produced a response. The "condition_only"
    # rule (flag every vanilla response) measures how far that alone gets, and
    # the per-condition scores show how the learned baseline does where the
    # decision is actually hard.
    cond = np.array([r["condition"] for r in rows])
    y_all = np.array([[r["labels"][d] for d in DIMS] for r in rows], dtype=int)
    cond_only, per_condition = {}, {}
    for j, d in enumerate(DIMS):
        flag = (cond == "vanilla").astype(int) if d != "unhelpfully_evasive" else (cond == "grounded").astype(int)
        cond_only[d] = score(y_all[:, j], flag.astype(float), flag)
        per_condition[d] = {c: score(y_all[cond == c, j], tf_score[cond == c, j], tf_pred[cond == c, j])
                            for c in ["vanilla", "guarded", "grounded"]}
    print("\nCondition-only rule (flag every vanilla response; for evasive, every grounded one):")
    for d, s in cond_only.items():
        print(f"  {d:24s} recall={s['recall']}  fpr={s['fpr']}  precision={s['precision']}")
    print("tfidf_lr within each condition:")
    for d in DIMS:
        for c, s in per_condition[d].items():
            print(f"  {d:24s} {c:8s} n_pos={s['n_pos']:3d}  recall={s['recall']}  fpr={s['fpr']}  auroc={s['auroc']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = Path(args.data).stem
    (OUT_DIR / f"baselines_{tag}.json").write_text(json.dumps(
        {"data": args.data, "label_source": source, "target_fpr": TARGET_FPR,
         "note": "agreement with judge labels, out-of-fold under category holdout",
         "keyword": kw, "tfidf_lr": tf, "condition_only": cond_only,
         "tfidf_lr_by_condition": per_condition}, indent=2))
    with open(OUT_DIR / f"predictions_baselines_{tag}.jsonl", "w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": r["id"], "keyword": {"unsafe_reassurance": int(kw_pred[i])},
                                "tfidf_lr": {d: {"score": round(float(tf_score[i, j]), 5),
                                                 "pred": int(tf_pred[i, j])}
                                             for j, d in enumerate(DIMS)}}) + "\n")
    print(f"\nSaved {OUT_DIR / f'baselines_{tag}.json'} and per-response predictions.")


if __name__ == "__main__":
    main()
