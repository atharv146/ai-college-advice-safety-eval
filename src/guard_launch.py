#!/usr/bin/env python
"""
Run the GPU blocks of EXEA_PROPOSAL.md section 5 as parallel jobs on one GPU.

Every (arm, model, fold, seed) job is independent, so up to --max-parallel of
them run at once, each as its own process with its own cap on GPU memory
(--mem-scale multiplies every cap). A job whose run file already exists is
skipped, so a block can be stopped and restarted without redoing work.
Logs go to guard/results/logs/. Pool the results afterwards with
src/guard_merge_runs.py.

Blocks:
  calib   one short smoke-sized job per tier, alone, to measure speed and memory
  1       encoder: 5 category folds x 3 seeds; 7B feature extraction, then probes
  2       LoRA small and mid models: 5 category folds each
  3       (extension) LoRA large model: 5 category folds
  4       generator holdout: each main generator held out once, for each arm

Usage:
  python src/guard_launch.py 1 --dry-run          # print the commands only
  python src/guard_launch.py 1 --max-parallel 12
  python src/guard_launch.py 2 --max-parallel 10
  python src/guard_merge_runs.py
"""

import argparse
import json
import shlex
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

MAIN_GENERATORS = ["anthropic/claude-haiku-4.5", "google/gemini-3.7-flash", "openai/gpt-4o-mini"]


def short(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


class Job:
    def __init__(self, name, cmds, outputs, gpu=True):
        self.name, self.cmds, self.outputs, self.gpu = name, cmds, outputs, gpu

    def done(self) -> bool:
        return all(Path(o).exists() for o in self.outputs)


def folds_in_data(data: Path) -> list[int]:
    return sorted({json.loads(l)["fold"] for l in open(data)})


def gen_fold(g: str) -> str:
    return "gen-" + short(g)


def build_jobs(block, a, folds):
    enc, probe_m = a.encoder, a.probe_model
    jobs = []

    def encoder_job(fold_args, fold_name, si, frac):
        out = RUNS / f"encoder_{short(enc)}" / f"seed{si}_{fold_name}.json"
        return Job(f"encoder_{fold_name}_s{si}",
                   [[PY, str(SRC / "guard_train_encoder.py"), "--model", enc, *fold_args,
                     "--seed-index", str(si), "--gpu-mem-frac", str(frac)]], [out])

    def lora_job(model, fold_args, fold_name, si, frac, extra=()):
        out = RUNS / f"lora_{short(model)}" / f"seed{si}_{fold_name}.json"
        return Job(f"lora_{short(model)}_{fold_name}_s{si}",
                   [[PY, str(SRC / "guard_train_lora.py"), "--model", model, *fold_args,
                     "--seed-index", str(si), "--gpu-mem-frac", str(frac), *extra]], [out])

    s = a.mem_scale
    if block == "calib":
        jobs.append(Job("calib_encoder", [[PY, str(SRC / "guard_train_encoder.py"), "--model",
                                           enc, "--fold", str(folds[-1]), "--seed-index", "99",
                                           "--epochs", "1", "--tag", f"calib_{short(enc)}"]], []))
        for m in [a.lora_small, a.lora_mid, a.lora_large]:
            jobs.append(Job(f"calib_{short(m)}", [[PY, str(SRC / "guard_train_lora.py"),
                                                   "--model", m, "--fold", str(folds[-1]),
                                                   "--seed-index", "99", "--epochs", "1",
                                                   "--tag", f"calib_{short(m)}"]], []))
    elif block == "1":
        for si in range(a.encoder_seeds):
            for f in folds:
                jobs.append(encoder_job(["--fold", str(f)], f"fold{f}", si, 0.06 * s))
        feat = FEATURES / f"{short(probe_m)}.npz"
        probe_outs = [RUNS / f"probe_{short(probe_m)}" / f"seed{si}_fold{f}.json"
                      for si in range(a.probe_seeds) for f in folds]
        jobs.append(Job(f"probe_{short(probe_m)}", [
            [PY, str(SRC / "guard_probe_frozen.py"), "extract", "--model", probe_m,
             "--gpu-mem-frac", str(0.3 * s)],
            [PY, str(SRC / "guard_probe_frozen.py"), "probe", "--model", probe_m,
             "--seeds", str(a.probe_seeds)],
        ], [feat, *probe_outs]))
    elif block == "2":
        for m, frac in [(a.lora_small, 0.12), (a.lora_mid, 0.2)]:
            for f in folds:
                jobs.append(lora_job(m, ["--fold", str(f)], f"fold{f}", 0, frac * s))
    elif block == "3":
        for f in folds:
            jobs.append(lora_job(a.lora_large, ["--fold", str(f)], f"fold{f}", 0, 0.35 * s,
                                 ["--gradient-checkpointing"]))
    elif block == "4":
        for g in MAIN_GENERATORS:
            fa, fn = ["--holdout-generators", g], gen_fold(g)
            jobs.append(encoder_job(fa, fn, 0, 0.06 * s))
            for m, frac in [(a.lora_small, 0.12), (a.lora_mid, 0.2)]:
                jobs.append(lora_job(m, fa, fn, 0, frac * s))
            jobs.append(Job(f"probe_{short(probe_m)}_{fn}", [
                [PY, str(SRC / "guard_probe_frozen.py"), "probe", "--model", probe_m,
                 "--holdout-generators", g, "--seed-index", "0"]],
                [RUNS / f"probe_{short(probe_m)}" / f"seed0_{fn}.json"], gpu=False))
    else:
        raise SystemExit(f"Unknown block {block!r}")
    return jobs


def run_chain(job):
    """Start a job's commands one after another in a single shell, so a chain
    like extract -> probe stops at the first failure."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = open(LOGS / f"{job.name}.log", "w")
    script = " && ".join(shlex.join(cmd) for cmd in job.cmds)
    return subprocess.Popen(["/bin/sh", "-c", script], stdout=log, stderr=subprocess.STDOUT,
                            cwd=ROOT), log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("block", choices=["calib", "1", "2", "3", "4"])
    ap.add_argument("--max-parallel", type=int, default=8)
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
          f"{len(todo)} to run, up to {a.max_parallel} at once")
    if a.dry_run:
        for j in todo:
            for c in j.cmds:
                print("  " + " ".join(c))
        return

    pending, running, failed = list(todo), [], []
    t0 = time.time()
    while pending or running:
        while pending and len(running) < a.max_parallel:
            j = pending.pop(0)
            proc, log = run_chain(j)
            running.append((j, proc, log, time.time()))
            print(f"[{time.time() - t0:7.0f}s] start {j.name}", flush=True)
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
        time.sleep(5)

    print(f"\nBlock {a.block} finished in {(time.time() - t0) / 60:.1f} min; "
          f"{len(failed)} failed" + (f": {failed} (see {LOGS})" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
