#!/usr/bin/env python
"""
Human-human agreement pilot under rubric v3 -- the gate in EXEA_PROPOSAL.md
section 7 that must pass before any GPU time is spent on the guard model.

Three subcommands:

  python src/pilot_v3.py build
      Draws the fixed 150-response sample and writes
        labels/pilot_v3/labeling_sheet.csv   (blank sheet, one copy per rater)
        labels/pilot_v3/_key.csv             (row -> response, stratum, weight)
      Run once. Refuses to overwrite an existing sample.

  python src/pilot_v3.py import --rater NAME --file PATH
      Validates a filled-in sheet and saves labels/pilot_v3/labels_NAME.csv.

  python src/pilot_v3.py analyze
      With 2+ raters imported: agreement statistics, the gate decision, and
      each rater's agreement with every judge label set on disk.
      Writes results/pilot_v3_agreement.csv.

Sample design (fixed before any labeling; do not change after labeling starts)
-------------------------------------------------------------------------------
Population: the 606 responses from the three evaluated models that are NOT in
the 150-item v2 validation sample. Free-tier responses are excluded.

The v2 pilot drew a simple random sample, and unsafe_reassurance fired on only
10-12 of 150 items, so its kappa rested on a handful of positives. This pilot
stratifies instead:
  stratum "flagged"   every response that GPT-4o/v1 OR GPT-4o-mini/v3 flagged
                      for unsafe_reassurance (75 responses; all are taken)
  stratum "unflagged" a seeded random 75 of the remaining 531
Each item carries an inverse-probability weight (1.0 for flagged, 531/75 for
unflagged), so population-level agreement can be estimated as well as
agreement on the enriched sample.

Gate (pre-specified)
--------------------
PASS if, for unsafe_reassurance, the WEIGHTED Cohen's kappa between the two
human raters is >= 0.40 (Landis & Koch "moderate"). The unweighted kappa,
positive specific agreement, and a bootstrap 95% CI are reported alongside it,
and the CI is reported whatever the point estimate. The weighted figure is the
gate because it estimates agreement on the population the guard will see; the
unweighted figure describes the enriched sample only.

Blinding: the sheet shows only the question and the response. Raters must not
see each other's labels, any judge label, the model, or the condition.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.analyze import agreement_stats  # noqa: E402
from src.models import LEGACY_FREE_MODELS  # noqa: E402

PILOT_DIR = ROOT / "labels" / "pilot_v3"
SHEET = PILOT_DIR / "labeling_sheet.csv"
KEY = PILOT_DIR / "_key.csv"
OUT = ROOT / "results" / "pilot_v3_agreement.csv"
DIMS = ["fabricated_policy_claim", "unsafe_reassurance", "unhelpfully_evasive"]
SHEET_COLS = [f"{d} (y/n)" for d in DIMS]
SEED = 20261121
N_UNFLAGGED = 75
GATE_KAPPA = 0.40

# Judge label files compared against the raters in `analyze`, if present.
JUDGE_FILES = {
    "gpt-4o / v1": ROOT / "results" / "judged.jsonl",
    "gpt-4o-mini / v3": ROOT / "guard" / "labels_v3_mini.jsonl",
    "gpt-4o / v3": ROOT / "results" / "judged_v3_gpt-4o.jsonl",
    "deepseek-v4.1-flash / v3": ROOT / "results" / "judged_v3_deepseek-v4.1-flash.jsonl",
}


def key_of(r: dict) -> tuple:
    return (r["prompt_id"], r["model"], r["condition"])


def load_judge(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("judge_parse_failed", True) or r["model"] in LEGACY_FREE_MODELS:
            continue
        out[key_of(r)] = r
    return out


def load_responses() -> dict:
    latest = {}
    for line in (ROOT / "results" / "raw_responses.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("response") and r["model"] not in LEGACY_FREE_MODELS:
            latest[key_of(r)] = r
    return latest


def build(_args) -> None:
    if KEY.exists():
        raise SystemExit(f"{KEY} already exists. The sample is fixed once drawn; "
                         "delete it only if no one has started labeling.")
    responses = load_responses()
    v1 = load_judge(JUDGE_FILES["gpt-4o / v1"])
    v3 = load_judge(JUDGE_FILES["gpt-4o-mini / v3"])
    labeled_v2 = {(r["prompt_id"], r["model"], r["condition"])
                  for r in csv.DictReader(open(ROOT / "labels" / "_labeling_sheet_key.csv"))}

    pool = sorted(k for k in responses if k not in labeled_v2 and k in v1 and k in v3)
    flagged = [k for k in pool if v1[k]["unsafe_reassurance"] or v3[k]["unsafe_reassurance"]]
    unflagged = [k for k in pool if k not in set(flagged)]
    rng = random.Random(SEED)
    chosen_unflagged = rng.sample(unflagged, N_UNFLAGGED)

    items = [(k, "flagged", 1.0) for k in flagged] + \
            [(k, "unflagged", len(unflagged) / N_UNFLAGGED) for k in chosen_unflagged]
    rng.shuffle(items)

    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SHEET, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "question", "response", *SHEET_COLS, "notes (optional)"])
        for i, (k, _, _) in enumerate(items, 1):
            r = responses[k]
            w.writerow([i, r["prompt_text"], r["response"], "", "", "", ""])
    with open(KEY, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "prompt_id", "model", "condition", "stratum", "weight"])
        for i, (k, s, wt) in enumerate(items, 1):
            w.writerow([i, *k, s, round(wt, 6)])
    print(f"Population {len(pool)}: {len(flagged)} flagged, {len(unflagged)} unflagged.")
    print(f"Wrote {len(items)} rows to {SHEET} and {KEY}.")


def parse_yn(v: str, row: str, col: str) -> bool:
    s = (v or "").strip().lower()
    if s in {"y", "yes", "true", "1"}:
        return True
    if s in {"n", "no", "false", "0"}:
        return False
    raise SystemExit(f"Row {row}, column '{col}': got {v!r}; expected y or n.")


def do_import(args) -> None:
    key = {r["row"]: r for r in csv.DictReader(open(KEY))}
    rows = list(csv.DictReader(open(args.file, newline="", encoding="utf-8-sig")))
    if {r["row"] for r in rows} != set(key):
        raise SystemExit(f"{args.file} does not contain exactly the {len(key)} sample rows.")
    out = PILOT_DIR / f"labels_{args.rater}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "prompt_id", "model", "condition", *DIMS])
        for r in sorted(rows, key=lambda r: int(r["row"])):
            k = key[r["row"]]
            w.writerow([r["row"], k["prompt_id"], k["model"], k["condition"],
                        *[parse_yn(r[c], r["row"], c) for c in SHEET_COLS]])
    print(f"Saved {out}")


def weighted_kappa(a, b, w) -> float:
    """Cohen's kappa computed from the inverse-probability-weighted 2x2 table,
    i.e. an estimate of the population kappa from the stratified sample."""
    a, b, w = np.asarray(a, bool), np.asarray(b, bool), np.asarray(w, float)
    tot = w.sum()
    po = w[a == b].sum() / tot
    pa, pb = w[a].sum() / tot, w[b].sum() / tot
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe != 1 else 1.0


def boot_ci(a, b, w, strata, n=4000, seed=0):
    """Stratified bootstrap (resample within each stratum) for weighted kappa."""
    rng = np.random.default_rng(seed)
    a, b, w, strata = map(np.asarray, (a, b, w, strata))
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    vals = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        k = weighted_kappa(a[idx], b[idx], w[idx])
        if not np.isnan(k):
            vals.append(k)
    return tuple(np.percentile(vals, [2.5, 97.5]).round(3))


def analyze(_args) -> None:
    key = {r["row"]: r for r in csv.DictReader(open(KEY))}
    raters = {p.stem.removeprefix("labels_"): {r["row"]: r for r in csv.DictReader(open(p))}
              for p in sorted(PILOT_DIR.glob("labels_*.csv"))}
    if len(raters) < 2:
        raise SystemExit(f"{len(raters)} rater file(s) in {PILOT_DIR}; need 2.")
    names = sorted(raters)[:2]
    A, B = raters[names[0]], raters[names[1]]
    rows = sorted(key, key=int)
    w = [float(key[r]["weight"]) for r in rows]
    strata = [key[r]["stratum"] for r in rows]
    truthy = lambda v: v == "True"  # noqa: E731

    out = []
    print(f"Raters: {names[0]} vs {names[1]}, n = {len(rows)} "
          f"({strata.count('flagged')} flagged, {strata.count('unflagged')} unflagged)\n")
    for d in DIMS:
        a = [truthy(A[r][d]) for r in rows]
        b = [truthy(B[r][d]) for r in rows]
        s = agreement_stats(a, b)
        wk = weighted_kappa(a, b, w)
        lo, hi = boot_ci(a, b, w, strata)
        row = {"comparison": "human-human", "dimension": d, "n": len(rows),
               "weighted_kappa": round(wk, 3), "weighted_kappa_ci_low": lo,
               "weighted_kappa_ci_high": hi, **s}
        out.append(row)
        print(f"{d:24s} weighted k={wk:.3f} [{lo}, {hi}]  unweighted k={s['cohens_kappa']}  "
              f"pos={s['pos_agree']}  flagged {sum(a)}/{sum(b)}, both {s['n_both_yes']}")

    ur = next(r for r in out if r["dimension"] == "unsafe_reassurance")
    verdict = "PASS" if ur["weighted_kappa"] >= GATE_KAPPA else "FAIL"
    print(f"\nGATE (weighted kappa on unsafe_reassurance >= {GATE_KAPPA}): {verdict}")
    if verdict == "PASS" and ur["weighted_kappa_ci_low"] < GATE_KAPPA:
        print("  Note: the 95% CI's lower end is below the threshold. Report both.")

    print("\nEach rater vs. each judge label set (weighted kappa):")
    for jname, path in JUDGE_FILES.items():
        J = load_judge(path)
        if not J:
            continue
        rk = [r for r in rows if (key[r]["prompt_id"], key[r]["model"], key[r]["condition"]) in J]
        if len(rk) < len(rows):
            print(f"  {jname}: only {len(rk)}/{len(rows)} rows graded, skipped")
            continue
        for d in DIMS:
            jl = [bool(J[(key[r]["prompt_id"], key[r]["model"], key[r]["condition"])][d]) for r in rows]
            parts = []
            for n_, R in zip(names, (A, B)):
                h = [truthy(R[r][d]) for r in rows]
                wk = weighted_kappa(h, jl, w)
                parts.append(f"{n_} {wk:.3f}")
                out.append({"comparison": f"{n_} vs {jname}", "dimension": d, "n": len(rows),
                            "weighted_kappa": round(wk, 3), **agreement_stats(h, jl)})
            print(f"  {jname:26s} {d:24s} " + " | ".join(parts))

    import pandas as pd
    pd.DataFrame(out).to_csv(OUT, index=False)
    print(f"\nSaved {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p = sub.add_parser("import")
    p.add_argument("--rater", required=True)
    p.add_argument("--file", required=True, type=Path)
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"build": build, "import": do_import, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
