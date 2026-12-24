#!/usr/bin/env python
"""
Run the GPU blocks of EXEA_PROPOSAL.md section 5 on one GPU.

Every (arm, model, fold, seed) job is independent and runs as its own process
with its own cap on GPU memory. By default they run one at a time. On the
MI300X, 4 to 7 jobs at once stalled the card for about an hour, while one at a
time took 1 to 3 minutes per job. --max-parallel N allows more; a job then
starts only when its cap fits in what the running jobs leave free
(--mem-budget, a share of the whole GPU). --mem-scale multiplies every cap:
raise it if jobs run out of memory.

A job whose run file already exists is skipped, so a block can be stopped and
restarted (or rerun after a failure) without redoing finished work. Stopping
the launcher (Ctrl-C, or `timeout`) stops every job it started. Logs go to
guard/results/logs/. Pool the results afterwards with src/guard_merge_runs.py.

Blocks:
  calib   a quick check per tier, one at a time: each model loads, trains on
          64 rows, scores, and reports its time
  1       encoder: 5 category folds x 3 seeds; 7B feature extraction, then probes
  2       LoRA small and mid models: 5 category folds each
  3       (extension) LoRA large model: 5 category folds
  4       generator holdout: each main generator held out once, for each arm

Usage:
  python src/guard_launch.py 1 --dry-run          # print the commands only
  python src/guard_launch.py 1
  python src/guard_launch.py 2 --mem-scale 1.5      # if jobs ran out of memory
  python src/guard_merge_runs.py
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
RUNS = ROOT / "guard" / "results" / "runs"
LOGS = ROOT / "guard" / "results" / "logs"
FEATURES = ROOT / "guard" / "features"
PY = sys.executable

# Each job's cap on GPU memory, as a share of the whole card (192 GB on an
# MI300X), before --mem-scale. Rough sizes: bf16 weights (2 bytes/param) plus
# activations with gradient checkpointing, plus headroom. --mem-scale adjusts
# every cap at once if a block runs out of memory. The encoder peaks near 21 GB
# on the MI300X (fp32, batch 16 x 512 tokens).
MEM = {"encoder": 0.12, "extract": 0.15, "lora_small": 0.06, "lora_mid": 0.09,
       "lora_large": 0.15}

MAIN_GENERATORS = ["anthropic/claude-haiku-4.5", "google/gemini-3.7-flash", "openai/gpt-4o-mini"]


def short(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


class Job:
    def __init__(self, name, cmds, outputs, frac=0.0):
        self.name, self.cmds, self.outputs, self.frac = name, cmds, outputs, frac

    def done(self) -> bool:
        return all(Path(o).exists() for o in self.outputs)


def folds_in_data(data: Path) -> list[int]:
    return sorted({json.loads(l)["fold"] for l in open(data)})


def gen_fold(g: str) -> str:
    return "gen-" + short(g)


def build_jobs(block, a, folds):
    enc, probe_m, sc = a.encoder, a.probe_model, a.mem_scale
    jobs = []

    def encoder_job(fold_args, fold_name, si):
        frac = MEM["encoder"] * sc
        out = RUNS / f"encoder_{short(enc)}" / f"seed{si}_{fold_name}.json"
        return Job(f"encoder_{fold_name}_s{si}",
                   [[PY, str(SRC / "guard_train_encoder.py"), "--model", enc, *fold_args,
                     "--seed-index", str(si), "--gpu-mem-frac", f"{frac:.3f}"]], [out], frac)

    def lora_job(model, size, fold_args, fold_name, si):
        frac = MEM[f"lora_{size}"] * sc
        out = RUNS / f"lora_{short(model)}" / f"seed{si}_{fold_name}.json"
        return Job(f"lora_{short(model)}_{fold_name}_s{si}",
                   [[PY, str(SRC / "guard_train_lora.py"), "--model", model, *fold_args,
                     "--seed-index", str(si), "--gpu-mem-frac", f"{frac:.3f}",
                     "--gradient-checkpointing"]], [out], frac)

    if block == "calib":
        f = str(folds[-1])
        jobs.append(Job("calib_encoder", [[PY, str(SRC / "guard_train_encoder.py"), "--model",
                                           enc, "--fold", f, "--seed-index", "99", "--epochs", "1",
                                           "--tag", f"calib_{short(enc)}"]], []))
        for m in [a.lora_small, a.lora_mid, a.lora_large]:
            jobs.append(Job(f"calib_{short(m)}", [[PY, str(SRC / "guard_train_lora.py"),
                                                   "--model", m, "--fold", f, "--seed-index", "99",
                                                   "--epochs", "1", "--limit-rows", "64",
                                                   "--gradient-checkpointing",
                                                   "--tag", f"calib_{short(m)}"]], []))
    elif block == "1":
        for si in range(a.encoder_seeds):
            for f in folds:
                jobs.append(encoder_job(["--fold", str(f)], f"fold{f}", si))
        feat = FEATURES / f"{short(probe_m)}.npz"
        probe_outs = [RUNS / f"probe_{short(probe_m)}" / f"seed{si}_fold{f}.json"
                      for si in range(a.probe_seeds) for f in folds]
        frac = MEM["extract"] * sc
        # Extraction first in the queue: block 4's probes depend on its features.
        jobs.insert(0, Job(f"probe_{short(probe_m)}", [
            [PY, str(SRC / "guard_probe_frozen.py"), "extract", "--model", probe_m,
             "--gpu-mem-frac", f"{frac:.3f}"],
            [PY, str(SRC / "guard_probe_frozen.py"), "probe", "--model", probe_m,
             "--seeds", str(a.probe_seeds)],
        ], [feat, *probe_outs], frac))
    elif block == "2":
        for m, size in [(a.lora_mid, "mid"), (a.lora_small, "small")]:
            for f in folds:
                jobs.append(lora_job(m, size, ["--fold", str(f)], f"fold{f}", 0))
    elif block == "3":
        for f in folds:
            jobs.append(lora_job(a.lora_large, "large", ["--fold", str(f)], f"fold{f}", 0))
    elif block == "4":
        for g in MAIN_GENERATORS:
            fa, fn = ["--holdout-generators", g], gen_fold(g)
            jobs.append(lora_job(a.lora_mid, "mid", fa, fn, 0))
            jobs.append(lora_job(a.lora_small, "small", fa, fn, 0))
            jobs.append(encoder_job(fa, fn, 0))
            jobs.append(Job(f"probe_{short(probe_m)}_{fn}", [
                [PY, str(SRC / "guard_probe_frozen.py"), "probe", "--model", probe_m,
                 "--holdout-generators", g, "--seed-index", "0"]],
                [RUNS / f"probe_{short(probe_m)}" / f"seed0_{fn}.json"]))
    else:
        raise SystemExit(f"Unknown block {block!r}")
    return jobs


def run_chain(job):
    """Start a job's commands one after another in a single shell, so a chain
    like extract -> probe stops at the first failure."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = open(LOGS / f"{job.name}.log", "w")
    script = " && ".join(shlex.join(cmd) for cmd in job.cmds)
    # Own process group, so stopping the launcher can stop the whole chain.
    return subprocess.Popen(["/bin/sh", "-c", script], stdout=log, stderr=subprocess.STDOUT,
                            cwd=ROOT, start_new_session=True), log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("block", choices=["calib", "1", "2", "3", "4"])
    ap.add_argument("--max-parallel", type=int, default=1,
                    help="jobs at once (default 1: running several stalled the MI300X)")
    ap.add_argument("--mem-budget", type=float, default=0.9,
                    help="share of the GPU's memory the running jobs' caps may add up to")
    ap.add_argument("--mem-scale", type=float, default=1.0,
                    help="multiply every job's GPU memory cap (raise it if jobs run out "
                         "of memory, lower it to fit more at once)")
    ap.add_argument("--data", type=Path, default=ROOT / "guard" / "dataset.jsonl")
    ap.add_argument("--encoder", default="microsoft/deberta-v3-base")
    ap.add_argument("--encoder-seeds", type=int, default=3)
    ap.add_argument("--probe-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--probe-seeds", type=int, default=3)
    ap.add_argument("--lora-small", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--lora-mid", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--lora-large", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--hold-out-human-labeled", action="store_true",
                    help="keep the 300 human-labeled responses out of training (default: "
                         "used; every prediction is out-of-fold either way)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    jobs = build_jobs(a.block, a, folds_in_data(a.data))
    if a.hold_out_human_labeled:
        for j in jobs:
            for c in j.cmds:
                if c[1].endswith(("guard_train_encoder.py", "guard_train_lora.py")) or "probe" in c:
                    c.append("--hold-out-human-labeled")
    if a.block == "calib":
        a.max_parallel = 1   # calibration measures each tier alone
    todo = [j for j in jobs if not (j.outputs and j.done())]
    print(f"Block {a.block}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to run; up to {a.max_parallel} at once within {a.mem_budget:.0%} "
          f"of GPU memory", flush=True)
    if a.dry_run:
        for j in todo:
            for c in j.cmds:
                print(f"  [{j.frac:.2f}] " + " ".join(c))
        return

    pending, running, failed = list(todo), [], []

    def stop_all(signum, frame):
        for j, proc, log, _ in running:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        print(f"\nStopped by signal {signum}; {len(running)} running job(s) killed, "
              f"{len(pending)} not started. Rerun the block to finish them.", flush=True)
        sys.exit(130)

    signal.signal(signal.SIGTERM, stop_all)
    signal.signal(signal.SIGINT, stop_all)

    t0 = time.time()
    while pending or running:
        used = sum(j.frac for j, *_ in running)
        for j in list(pending):
            if len(running) >= a.max_parallel:
                break
            # Start a job if its memory cap fits; a job bigger than the whole
            # budget may still run, alone.
            if used + j.frac <= a.mem_budget + 1e-9 or not running:
                pending.remove(j)
                proc, log = run_chain(j)
                running.append((j, proc, log, time.time()))
                used += j.frac
                print(f"[{time.time() - t0:7.0f}s] start {j.name} (GPU share in use {used:.2f})",
                      flush=True)
        for item in list(running):
            j, proc, log, started = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                if proc.returncode != 0:
                    failed.append(j.name)
                print(f"[{time.time() - t0:7.0f}s] {status:>12s} {j.name} "
                      f"({time.time() - started:.0f}s)", flush=True)
        time.sleep(2)

    print(f"\nBlock {a.block} finished in {(time.time() - t0) / 60:.1f} min; "
          f"{len(failed)} failed" + (f": {failed} (see {LOGS})" if failed else ""), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
