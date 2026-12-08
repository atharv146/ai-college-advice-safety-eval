#!/usr/bin/env python
"""
Pool the per-(fold, seed) run files written by the guard training scripts
(src/guard_train_encoder.py --fold, src/guard_probe_frozen.py probe,
src/guard_train_lora.py) into one result per arm and model.

For each seed, the out-of-fold predictions from all category folds are pooled
and scored once, exactly as the all-in-one encoder run does. A seed missing any
category fold is reported and left out of the pooled numbers rather than
pooled from a partial set. Generator-holdout runs are summarized separately.

Outputs, per run directory guard/results/runs/<arm>_<model>/:
  guard/results/<arm>_<model>_summary.json   pooled metrics, mean +- std over seeds
  guard/results/predictions_<arm>_<model>.jsonl
      per-response scores in the format src/guard_eval_gold.py reads, one
      predictor per seed ("<arm>_<model>_s<k>"), for scoring against humans

Usage:
  python src/guard_merge_runs.py                 # every run directory
  python src/guard_merge_runs.py lora_Qwen2.5-3B-Instruct
"""

import argparse
import json
from collections import defaultdict

import numpy as np

from guard_train_encoder import DATA_PATH, DIMS, RESULTS_DIR, RUNS_DIR, score, summarize


def merge_dir(run_dir, rows, all_folds):
    runs = [json.load(open(p)) for p in sorted(run_dir.glob("seed*_*.json"))]
    if not runs:
        return None
    by_seed = defaultdict(dict)
    gen_runs = []
    for r in runs:
        if isinstance(r["fold"], int):
            by_seed[r["seed_index"]][r["fold"]] = r
        else:
            gen_runs.append(r)

    idx_of = {r["id"]: i for i, r in enumerate(rows)}
    y_all = np.array([[float(r["labels"][d]) for d in DIMS] for r in rows], dtype=np.float32)
    seed_results, incomplete, preds_out = [], {}, defaultdict(dict)
    name = run_dir.name
    for si, folds in sorted(by_seed.items()):
        missing = sorted(set(all_folds) - set(folds))
        if missing:
            incomplete[si] = missing
            continue
        scores = np.zeros((len(rows), len(DIMS)), dtype=np.float32)
        preds = np.zeros((len(rows), len(DIMS)), dtype=np.int64)
        for f in all_folds:
            for p in folds[f]["predictions"]:
                i = idx_of[p["id"]]
                scores[i], preds[i] = p["scores"], p["preds"]
                preds_out[p["id"]][f"{name}_s{si}"] = {
                    d: {"score": p["scores"][j], "pred": p["preds"][j]} for j, d in enumerate(DIMS)}
        pooled = {d: score(y_all[:, j], scores[:, j], preds[:, j]) for j, d in enumerate(DIMS)}
        seed_results.append({"seed_index": si, "seed": folds[all_folds[0]]["seed"],
                             "pooled": pooled,
                             "per_fold": [folds[f]["fold_result"] for f in all_folds]})

    out = {"run_dir": name, "n_rows": len(rows), "folds": all_folds,
           "complete_seeds": [s["seed_index"] for s in seed_results],
           "incomplete_seeds": incomplete,
           "summary": summarize(seed_results) if seed_results else None,
           "seeds": seed_results,
           "generator_holdout": [{"fold": r["fold"], "seed_index": r["seed_index"],
                                  "fold_result": r["fold_result"]} for r in gen_runs]}
    return out, preds_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", help="run directory names under guard/results/runs/")
    ap.add_argument("--data", default=str(DATA_PATH))
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    all_folds = sorted({r["fold"] for r in rows})
    dirs = [RUNS_DIR / d for d in args.dirs] if args.dirs else \
        sorted(p for p in RUNS_DIR.glob("*") if p.is_dir() and "calib_" not in p.name)
    if not dirs:
        raise SystemExit(f"No run directories in {RUNS_DIR}")

    for d in dirs:
        res = merge_dir(d, rows, all_folds)
        if res is None:
            print(f"{d.name}: no run files")
            continue
        out, preds = res
        path = RESULTS_DIR / f"{d.name}_summary.json"
        json.dump(out, open(path, "w"), indent=2)
        if preds:
            with open(RESULTS_DIR / f"predictions_{d.name}.jsonl", "w") as f:
                for rid, v in preds.items():
                    f.write(json.dumps({"id": rid, **v}) + "\n")

        print(f"\n{d.name}: {len(out['complete_seeds'])} complete seed(s)"
              + (f", incomplete {out['incomplete_seeds']} (missing folds, not pooled)"
                 if out["incomplete_seeds"] else ""))
        if out["summary"]:
            print(f"  {'dimension':26s} {'n_pos':>6s} {'AUROC':>14s} {'recall@FPR<=.15':>16s} "
                  f"{'FPR':>14s}")
            for dim in DIMS:
                s = out["summary"][dim]
                fmt = lambda m: "      -       " if s[m] is None else \
                    f"{s[m]['mean']:.3f} ± {s[m]['std']:.3f}"
                print(f"  {dim:26s} {s['n_pos']:>6d} {fmt('auroc'):>14s} {fmt('recall'):>16s} "
                      f"{fmt('fpr'):>14s}")
        for g in out["generator_holdout"]:
            m = g["fold_result"]["metrics"]["unsafe_reassurance"]
            print(f"  generator holdout {g['fold']} seed {g['seed_index']}: "
                  f"UR auroc={m['auroc']} recall={m['recall']} fpr={m['fpr']}")
        print(f"  saved {path.name}")


if __name__ == "__main__":
    main()
