#!/usr/bin/env python
"""
Latency, throughput and memory of each guard at inference (EXEA_PROPOSAL.md
section 4). Times the same scoring code the results use, on real rows of the
dataset, after a warm-up. The LoRA guards are timed with the adapter merged
into the base weights, which is how one would be deployed; where no trained
adapter is given, the base model is timed instead, since a merged adapter does
not change the size or speed of a model.

The generative guards make three forward passes per response, one per verdict,
without reusing the cache between them, so their times are an upper bound.

Usage:
  python src/guard_speed.py --adapter guard/adapters/Qwen2.5-7B-Instruct_final_seed0
"""

import argparse
import gc
import json
import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from guard_train_encoder import DATA_PATH, DIMS, RESULTS_DIR, pick_device, predict
from guard_train_lora import Formatter, score_rows


def measure(name, fn, rows, n_single, batch, n_batch, device):
    cuda = device.type == "cuda"
    fn(rows[:batch], batch); fn(rows[:2], 1)               # warm-up
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for r in rows[:n_single]:
        t = time.perf_counter(); fn([r], 1); ts.append((time.perf_counter() - t) * 1000)
    mem1 = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    t = time.perf_counter(); fn(rows[:n_batch], batch); dt = time.perf_counter() - t
    out = {"guard": name, "ms_per_response_median": round(float(np.median(ts)), 1),
           "ms_per_response_p95": round(float(np.percentile(ts, 95)), 1), "n_single": len(ts),
           "batch_size": batch, "responses_per_second_batched": round(len(rows[:n_batch]) / dt, 1),
           "peak_gib_single": mem1 and round(mem1, 2),
           "peak_gib_batched": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None}
    print(json.dumps(out), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="microsoft/deberta-v3-base")
    ap.add_argument("--lora-models", nargs="*", default=[
        "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"])
    ap.add_argument("--adapter", default=None, help="a saved adapter, for its own base model")
    ap.add_argument("--n-single", type=int, default=60)
    ap.add_argument("--n-batch", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--note", default="", help="e.g. whether anything else was using the GPU")
    ap.add_argument("--out", default=str(RESULTS_DIR / "speed.json"))
    args = ap.parse_args()

    device = pick_device()
    rows = [json.loads(l) for l in open(DATA_PATH)]
    random.Random(0).shuffle(rows)
    m = (args.n_single, args.batch_size, args.n_batch, device)
    results = []

    tok = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.encoder, num_labels=len(DIMS), dtype=torch.float32).to(device).eval()
    results.append(measure("encoder " + args.encoder, lambda rs, b: predict(
        model, tok, rs, argparse.Namespace(max_len=512, batch_size=b), device), rows, *m))

    base_of = json.load(open(f"{args.adapter}/guard_config.json"))["base_model"] if args.adapter else None
    for name in args.lora_models:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        fmt = Formatter(tok, 1024, 128)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
        if name == base_of:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        model = model.to(device).eval()
        label = "generative " + name + (" (trained adapter, merged)" if name == base_of else "")
        results.append(measure(label, lambda rs, b: score_rows(
            model, fmt, rs, argparse.Namespace(eval_batch_size=b), device), rows, *m))

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    json.dump({"device": gpu, "note": args.note, "results": results}, open(args.out, "w"), indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
