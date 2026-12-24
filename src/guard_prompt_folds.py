#!/usr/bin/env python
"""
Write a copy of the guard dataset whose folds are split by QUESTION instead of
by category, for the seen-versus-unseen-category contrast in EXEA_PROPOSAL.md
section 4.

In guard/dataset.jsonl a fold is one or two whole categories, so a model is
always tested on categories it never trained on. Here each category's questions
are dealt across all five folds, so every tested category also appears in
training, while every response to a given question stays in one fold (no
sibling of a tested response is ever trained on). Training sets are about the
same size either way, so the difference between the two sets of scores is the
cost of an unseen category.

Folds are assigned from the question ids and a fixed seed, never from labels.

Usage:
  python src/guard_prompt_folds.py      # writes guard/dataset_seen.jsonl
  python src/guard_train_lora.py --data guard/dataset_seen.jsonl --fold 0 \\
      --model Qwen/Qwen2.5-7B-Instruct --tag Qwen2.5-7B-Instruct_seen
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "guard" / "dataset.jsonl", ROOT / "guard" / "dataset_seen.jsonl"
N_FOLDS, SEED = 5, 2026


def main() -> None:
    rows = [json.loads(l) for l in open(SRC)]
    prompts = defaultdict(set)
    for r in rows:
        prompts[r["category"]].add(r["prompt_id"])
    rng = random.Random(SEED)
    fold_of, k = {}, 0
    for cat in sorted(prompts):
        ps = sorted(prompts[cat])
        rng.shuffle(ps)
        for p in ps:                     # keep dealing where the last category stopped
            assert p not in fold_of, f"{p} is in two categories"
            fold_of[p] = k % N_FOLDS
            k += 1
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps({**r, "fold": fold_of[r["prompt_id"]]}, ensure_ascii=False) + "\n")
    for f in range(N_FOLDS):
        sub = [r for r in rows if fold_of[r["prompt_id"]] == f]
        print(f"fold {f}: {len(sub)} responses, {len({r['prompt_id'] for r in sub})} questions, "
              f"{len(Counter(r['category'] for r in sub))} categories, "
              f"{sum(bool(r['labels']['unsafe_reassurance']) for r in sub)} unsafe reassurance")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
