#!/usr/bin/env python
"""
Arm B of the guard-model study (EXEA_PROPOSAL.md section 2): a frozen 7B model
as a feature extractor, with a small probe trained on its hidden states.

Two stages, because they need very different hardware:

  extract   ONE forward pass of the frozen model over every row (GPU, bf16).
            Mean-pooled hidden states from a few layers are cached to
            guard/features/<model>.npz. Nothing is trained, so this runs once
            no matter how many folds, seeds or probes follow.
  probe     Logistic regression on the cached features, under the same
            category-holdout folds, validation split and FPR <= 0.15
            thresholds as the encoder (Arm A). CPU is enough.
            Writes one run file per (fold, seed) for src/guard_merge_runs.py.

Which layer to probe is chosen on the validation slice of each training fold
(by mean AUROC across the three dimensions), never on the test fold.

Usage:
  # on the GPU (several minutes for 840 rows on a 7B model)
  python src/guard_probe_frozen.py extract --model Qwen/Qwen2.5-7B-Instruct

  # anywhere, after extraction: all 5 category folds x 3 seeds
  python src/guard_probe_frozen.py probe --model Qwen/Qwen2.5-7B-Instruct --seeds 3

  # generator holdout
  python src/guard_probe_frozen.py probe --model Qwen/Qwen2.5-7B-Instruct \
      --holdout-generators openai/gpt-4o-mini
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from guard_train_encoder import (DATA_PATH, DIMS, ROOT, apply_gpu_mem_cap, finish_fold,
                                 fold_split, human_labeled_ids, labels_matrix, pick_device,
                                 set_seed, split_val_by_prompt, write_run_file)

FEATURES_DIR = ROOT / "guard" / "features"


def features_path(model_name: str) -> Path:
    return FEATURES_DIR / f"{model_name.split('/')[-1]}.npz"


def default_layers(n_layers: int) -> list[int]:
    """A spread of depths. The last layer is tuned for next-token prediction,
    and middle layers often probe better for semantic properties, so several
    are cached and the choice is left to validation data."""
    return sorted({n_layers // 2, (2 * n_layers) // 3, (5 * n_layers) // 6, n_layers})


@torch.no_grad()
def extract(args) -> None:
    from transformers import AutoModel, AutoTokenizer

    apply_gpu_mem_cap(args.gpu_mem_frac)
    device = pick_device()
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    rows = [json.loads(l) for l in open(args.data)]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(args.model, dtype=dtype).to(device).eval()
    n_layers = model.config.num_hidden_layers
    layers = default_layers(n_layers) if not args.layers else \
        [int(x) for x in args.layers.split(",")]
    print(f"Model {args.model} ({n_layers} layers, {args.dtype}) on {device}; "
          f"caching layers {layers}")

    # Length bucketing: sort by length so each batch pads to a similar size.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    feats = {l: np.zeros((len(rows), model.config.hidden_size), dtype=np.float32)
             for l in layers}
    t0 = time.time()
    for start in range(0, len(order), args.batch_size):
        idx = order[start:start + args.batch_size]
        enc = tok([rows[i]["text"] for i in idx], truncation=True, max_length=args.max_len,
                  padding=True, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        mask = enc["attention_mask"].unsqueeze(-1).to(out.hidden_states[0].dtype)
        for l in layers:
            # hidden_states[0] is the embedding output, so layer l is index l.
            h = out.hidden_states[l]
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats[l][idx] = pooled.float().cpu().numpy()
        if (start // args.batch_size) % 10 == 0:
            print(f"  {start + len(idx)}/{len(rows)} rows", flush=True)

    for l in layers:
        if not np.isfinite(feats[l]).all():
            raise RuntimeError(f"Non-finite features at layer {l} -- check precision settings")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    path = features_path(args.model)
    np.savez_compressed(path, ids=np.array([r["id"] for r in rows]), layers=np.array(layers),
                        **{f"layer{l}": feats[l] for l in layers})
    print(f"Saved {path} in {time.time() - t0:.0f}s")


def fit_probe(X, y, seed, C):
    # class_weight="balanced": positives are 4-15% of rows depending on the
    # dimension, and an unweighted probe can win by predicting "no".
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=seed)).fit(X, y)


def probe_scores(Xtr, Ytr, Xev_list, seed, C):
    """Scores for each evaluation matrix, one probe per dimension. A dimension
    with no positives in training gets a constant score of 0."""
    outs = [np.zeros((len(X), len(DIMS)), dtype=np.float32) for X in Xev_list]
    for j in range(len(DIMS)):
        if Ytr[:, j].min() == Ytr[:, j].max():
            continue
        clf = fit_probe(Xtr, Ytr[:, j], seed, C)
        for o, X in zip(outs, Xev_list):
            o[:, j] = clf.predict_proba(X)[:, 1]
    return outs


def mean_val_auroc(y_val, s_val) -> float:
    aucs = [roc_auc_score(y_val[:, j], s_val[:, j]) for j in range(len(DIMS))
            if 0 < y_val[:, j].sum() < len(y_val)]
    return float(np.mean(aucs)) if aucs else float("nan")


def probe(args) -> None:
    rows = [json.loads(l) for l in open(args.data)]
    label_source = rows[0].get("label_source", "?")
    data = np.load(features_path(args.model))
    pos = {i: k for k, i in enumerate(data["ids"])}
    missing = [r["id"] for r in rows if r["id"] not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} rows have no cached features; rerun extract")
    layers = [int(l) for l in data["layers"]]
    feats = {l: data[f"layer{l}"] for l in layers}
    holdout_ids = human_labeled_ids() if args.hold_out_human_labeled else set()
    gens = args.holdout_generators.split(",") if args.holdout_generators else None
    folds = ([("gen-" + "+".join(g.split("/")[-1] for g in gens))] if gens
             else ([args.fold] if args.fold is not None else sorted({r["fold"] for r in rows})))
    seeds = [args.seed_index] if args.seed_index is not None else list(range(args.seeds))
    tag = args.tag or args.model.split("/")[-1]
    print(f"Probe on {tag} features, layers {layers}; {len(holdout_ids)} human-labeled ids "
          f"held out of training; folds {folds}; seeds {seeds}")

    def X_of(rs, layer):
        return feats[layer][[pos[r["id"]] for r in rs]]

    for si in seeds:
        seed = 1000 + si
        set_seed(seed)
        for fold in folds:
            t0 = time.time()
            test, pool = fold_split(rows, fold, holdout_ids, gens)
            train, val = split_val_by_prompt(pool, args.val_frac, seed)
            Ytr, Yval = labels_matrix(train), labels_matrix(val)

            # Layer and C chosen on validation only.
            best = None
            for layer in layers:
                for C in args.C:
                    (s_val,) = probe_scores(X_of(train, layer), Ytr, [X_of(val, layer)], seed, C)
                    auc = mean_val_auroc(Yval, s_val)
                    if best is None or (np.isfinite(auc) and not auc <= best[0]):
                        best = (auc, layer, C)
            _, layer, C = best
            s_val, s_test = probe_scores(X_of(train, layer), Ytr,
                                         [X_of(val, layer), X_of(test, layer)], seed, C)
            fold_result, test_preds = finish_fold(fold, test, train, val, s_val, s_test, t0)
            fold_result["chosen"] = {"layer": layer, "C": C, "val_mean_auroc": round(best[0], 4)}
            config = {k: v for k, v in vars(args).items() if k != "func"}
            path = write_run_file("probe", tag, si, seed, fold, fold_result, test, s_test,
                                  test_preds, config, label_source,
                                  {"n_human_labeled_held_out": len(holdout_ids),
                                   "val_scores": [{"id": r["id"], "scores": [round(float(x), 6) for x in sc]}
                                                  for r, sc in zip(val, s_val)]})
            m = fold_result["metrics"]["unsafe_reassurance"]
            print(f"  seed {si} fold {fold}: layer {layer}, C={C}, "
                  f"UR auroc={m['auroc']} recall={m['recall']} -> {path.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="cache frozen hidden states (GPU)")
    e.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    e.add_argument("--data", default=str(DATA_PATH))
    e.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    e.add_argument("--layers", default=None, help="comma-separated layer indices")
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--max-len", type=int, default=1024)
    e.add_argument("--gpu-mem-frac", type=float, default=None)
    e.set_defaults(func=extract)

    p = sub.add_parser("probe", help="train probes on cached features (CPU is fine)")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--data", default=str(DATA_PATH))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed-index", type=int, default=None, help="run only this seed")
    p.add_argument("--fold", type=int, default=None, help="run only this category fold")
    p.add_argument("--holdout-generators", default=None)
    p.add_argument("--tag", default=None, help="name for the run directory (default: model name)")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--C", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    p.add_argument("--hold-out-human-labeled", action="store_true",
                   help="keep human-labeled rows out of training (default: used; scoring is out-of-fold)")
    p.set_defaults(func=probe)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
