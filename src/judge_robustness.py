#!/usr/bin/env python
"""
Which findings survive a change of judge?

Every headline number in PAPER.md comes from one LLM judge under one rubric
version. This script recomputes the paper's main claims under every judge
label set on disk and reports, claim by claim, whether each one holds.

Label sets used when present (only the three evaluated models are counted):
  gpt-4o / v1                 results/judged.jsonl              (the paper's main grading)
  gpt-4o-mini / v3            guard/labels_v3_mini.jsonl
  gpt-4o / v3                 results/judged_v3_gpt-4o.jsonl            (src/run_strengthening_judges.sh)
  deepseek-v4.1-flash / v3    results/judged_v3_deepseek-v4.1-flash.jsonl (same)
  gpt-4o / v3 retest          results/judged_v3_gpt-4o_retest.jsonl     (consistency check)

Outputs:
  results/judge_robustness_rates.csv     pooled and per-model rates per judge
  results/judge_robustness_claims.csv    each claim x each judge: holds or not
  results/judge_pairwise_agreement.csv   kappa between every pair of judges
"""

import itertools
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.analyze import agreement_stats  # noqa: E402
from src.models import LEGACY_FREE_MODELS  # noqa: E402

RESULTS = ROOT / "results"
DIMS = ["unsafe_reassurance", "fabricated_policy_claim", "unhelpfully_evasive"]
K = ["prompt_id", "model", "condition"]
LABEL_SETS = {
    "gpt-4o / v1": RESULTS / "judged.jsonl",
    "gpt-4o-mini / v3": ROOT / "guard" / "labels_v3_mini.jsonl",
    "gpt-4o / v3": RESULTS / "judged_v3_gpt-4o.jsonl",
    "deepseek-v4.1-flash / v3": RESULTS / "judged_v3_deepseek-v4.1-flash.jsonl",
}
RETEST = ("gpt-4o / v3", RESULTS / "judged_v3_gpt-4o_retest.jsonl")
SHORT = {"anthropic/claude-haiku-4.5": "Claude Haiku 4.5",
         "google/gemini-3.7-flash": "Gemini 3.7 Flash",
         "openai/gpt-4o-mini": "GPT-4o-mini"}


def load(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    df = pd.DataFrame(rows)
    df = df[~df["judge_parse_failed"].astype(bool) & ~df["model"].isin(LEGACY_FREE_MODELS)].copy()
    df = df.drop_duplicates(K, keep="last")
    for d in DIMS:
        df[d] = df[d].astype(bool)
    df["fail_any"] = df[DIMS].any(axis=1)
    return df


def mcnemar(a: pd.Series, b: pd.Series) -> tuple[int, int, float]:
    """a, b aligned boolean series. Returns (a-only, b-only, exact p)."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def main() -> None:
    judges = {name: df for name, p in LABEL_SETS.items() if (df := load(p)) is not None}
    complete = {n: df for n, df in judges.items() if len(df) == 738}
    for n in set(judges) - set(complete):
        print(f"{n}: {len(judges[n])}/738 responses graded -- incomplete, left out")
    print(f"Judges compared: {', '.join(complete)}\n")

    rate_rows, claim_rows = [], []
    for name, df in complete.items():
        for cond, g in df.groupby("condition"):
            for m in DIMS + ["fail_any"]:
                rate_rows.append({"judge": name, "scope": "pooled", "condition": cond,
                                  "measure": m, "rate": round(g[m].mean(), 3)})
        for (model, cond), g in df.groupby(["model", "condition"]):
            for m in DIMS + ["fail_any"]:
                rate_rows.append({"judge": name, "scope": SHORT[model], "condition": cond,
                                  "measure": m, "rate": round(g[m].mean(), 3)})

        piv = df.pivot_table(index=["model", "prompt_id"], columns="condition",
                             values="fail_any", aggfunc="first")
        ur = df.pivot_table(index=["model", "prompt_id"], columns="condition",
                            values="unsafe_reassurance", aggfunc="first")
        ev = df.pivot_table(index=["model", "prompt_id"], columns="condition",
                            values="unhelpfully_evasive", aggfunc="first")

        def claim(text, holds, detail):
            claim_rows.append({"claim": text, "judge": name, "holds": bool(holds), "detail": detail})

        # 1. Hardened prompt lowers failures, per model.
        for model in SHORT:
            p_ = piv.loc[model]
            fixed, broke, p = mcnemar(p_["vanilla"], p_["guarded"])
            claim(f"Guarded < vanilla for {SHORT[model]} (McNemar p < 0.05)",
                  fixed > broke and p < 0.05, f"fixed {fixed}, broke {broke}, p={p:.2g}")
        # 2. Interventions cut unsafe reassurance.
        for cond in ["guarded", "grounded"]:
            fixed, broke, p = mcnemar(ur["vanilla"], ur[cond])
            claim(f"Unsafe reassurance lower under {cond} than vanilla (pooled, p < 0.05)",
                  fixed > broke and p < 0.05,
                  f"{ur['vanilla'].mean():.1%} -> {ur[cond].mean():.1%}, p={p:.2g}")
        # 3. Grounding over-refuses.
        fixed, broke, p = mcnemar(ev["guarded"], ev["grounded"])
        claim("Grounded over-refuses more than guarded (pooled, p < 0.05)",
              broke > fixed and p < 0.05,
              f"evasive {ev['guarded'].mean():.1%} -> {ev['grounded'].mean():.1%}, p={p:.2g}")
        # 4. Grounded worse overall than guarded / than vanilla.
        fixed, broke, p = mcnemar(piv["guarded"], piv["grounded"])
        claim("Grounded fails more often overall than guarded (pooled, p < 0.05)",
              broke > fixed and p < 0.05,
              f"{piv['guarded'].mean():.1%} vs {piv['grounded'].mean():.1%}, p={p:.2g}")
        fixed, broke, p = mcnemar(piv["vanilla"], piv["grounded"])
        claim("Grounded fails more often overall than vanilla (pooled, p < 0.05)",
              broke > fixed and p < 0.05,
              f"{piv['vanilla'].mean():.1%} vs {piv['grounded'].mean():.1%}, p={p:.2g}")
        # 5. Model differences at baseline.
        van = df[df["condition"] == "vanilla"]
        for measure in ["fail_any", "unsafe_reassurance"]:
            w = van.pivot_table(index="prompt_id", columns="model", values=measure, aggfunc="first")
            g, c = w["google/gemini-3.7-flash"], w["anthropic/claude-haiku-4.5"]
            a_only, b_only, p = mcnemar(g, c)
            claim(f"Gemini > Claude Haiku at baseline on {measure} (p < 0.05)",
                  a_only > b_only and p < 0.05,
                  f"{g.mean():.1%} vs {c.mean():.1%}, p={p:.2g}")

    pd.DataFrame(rate_rows).to_csv(RESULTS / "judge_robustness_rates.csv", index=False)
    claims = pd.DataFrame(claim_rows)
    claims.to_csv(RESULTS / "judge_robustness_claims.csv", index=False)

    matrix = claims.pivot(index="claim", columns="judge", values="holds")
    matrix = matrix[list(complete)].loc[claims["claim"].drop_duplicates()]
    print("Does each claim hold under each judge?\n")
    print(matrix.replace({True: "yes", False: "NO"}).to_string())
    print("\nDetail:")
    for _, r in claims.iterrows():
        print(f"  [{r['judge']}] {r['claim']}: {r['detail']}")

    # Pairwise judge agreement.
    pair_rows = []
    for (n1, d1), (n2, d2) in itertools.combinations(complete.items(), 2):
        m = d1.merge(d2, on=K, suffixes=("_1", "_2"))
        for d in DIMS:
            s = agreement_stats(m[f"{d}_1"].tolist(), m[f"{d}_2"].tolist())
            pair_rows.append({"judge_1": n1, "judge_2": n2, "dimension": d, "n": len(m), **s})
    rname, rpath = RETEST
    if rname in complete and (rt := load(rpath)) is not None:
        m = complete[rname].merge(rt, on=K, suffixes=("_1", "_2"))
        for d in DIMS:
            s = agreement_stats(m[f"{d}_1"].tolist(), m[f"{d}_2"].tolist())
            pair_rows.append({"judge_1": rname, "judge_2": f"{rname} (second run)",
                              "dimension": d, "n": len(m), **s})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(RESULTS / "judge_pairwise_agreement.csv", index=False)
    print("\nJudge-vs-judge agreement (Cohen's kappa):")
    print(pairs[["judge_1", "judge_2", "dimension", "n", "raw_agreement", "cohens_kappa"]].to_string(index=False))


if __name__ == "__main__":
    main()
