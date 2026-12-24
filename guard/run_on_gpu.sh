#!/usr/bin/env bash
# One-sitting GPU run for the guard study (EXEA_PROPOSAL.md section 5).
#
# Start it inside tmux, or with nohup, so a dropped SSH connection does not
# stop it (see guard/GPU_RUNBOOK.md):
#
#   nohup bash guard/run_on_gpu.sh > guard_run.log 2>&1 &
#   tail -f guard_run.log
#
# What it does, in order, with a time cap on each step:
#   setup    Python environment (reusing the machine's ROCm PyTorch), packages,
#            model downloads
#   calib    each model loads, trains briefly and scores, one at a time
#   block 1  encoder (5 folds x 3 seeds) + 7B feature extraction and probes
#   block 2  1.5B and 3B LoRA, 5 folds each
#   block 4  generator holdout for every arm
#   block 3  7B LoRA, 5 folds -- only if there is time left
#   finish   merge, score against the human labels, pack everything into
#            guard_gpu_results.tgz to copy back to the laptop
#
# Jobs run one at a time: several at once stalled the MI300X on 2026-12-21.
# Every block skips jobs that already finished, so if anything stops, running
# the script again picks up where it left off.
#
# Overridable with environment variables, e.g. BLOCK3_LATEST_MIN=120.

set -uo pipefail
cd "$(dirname "$0")/.."

START=$(date +%s)
mins() { echo $(( ($(date +%s) - START) / 60 )); }
say() { echo "[$(date +%H:%M) | $(mins) min] $*"; }

# Time caps, in minutes. The whole sitting is 5 hours (300 min).
CALIB_MIN=${CALIB_MIN:-25}
BLOCK1_MIN=${BLOCK1_MIN:-50}
BLOCK2_MIN=${BLOCK2_MIN:-60}
BLOCK4_MIN=${BLOCK4_MIN:-35}
BLOCK3_MIN=${BLOCK3_MIN:-60}
BLOCK3_LATEST_MIN=${BLOCK3_LATEST_MIN:-170}   # don't start block 3 after this
FINISH_BY_MIN=${FINISH_BY_MIN:-260}           # leave time to copy results off

# Models (defaults match src/guard_launch.py).
ENCODER=${ENCODER:-microsoft/deberta-v3-base}
LORA_SMALL=${LORA_SMALL:-Qwen/Qwen2.5-1.5B-Instruct}
LORA_MID=${LORA_MID:-Qwen/Qwen2.5-3B-Instruct}
LORA_LARGE=${LORA_LARGE:-Qwen/Qwen2.5-7B-Instruct}
PROBE_MODEL=${PROBE_MODEL:-$LORA_LARGE}
MODEL_ARGS=(--encoder "$ENCODER" --lora-small "$LORA_SMALL" --lora-mid "$LORA_MID"
            --lora-large "$LORA_LARGE" --probe-model "$PROBE_MODEL")
EXTRA_LAUNCH_ARGS=${EXTRA_LAUNCH_ARGS:-}

export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

# macOS has no `timeout` (only for rehearsing this script on a laptop):
# run without caps there.
command -v timeout > /dev/null || timeout() { shift; "$@"; }

# ---------------------------------------------------------------- setup
if [ -z "${PY:-}" ]; then
  say "setup: Python environment"
  # --system-site-packages: use the PyTorch for ROCm already on the machine.
  [ -d .venv-gpu ] || python3 -m venv --system-site-packages .venv-gpu
  PY=.venv-gpu/bin/python
fi

if [ -z "${SKIP_GPU_CHECK:-}" ]; then
  if ! "$PY" - <<'EOF'
import sys
try:
    import torch
except ImportError:
    print("PyTorch is not installed. Install the ROCm build first, matching the machine's "
          "ROCm version (ask the machine's owner), e.g.\n"
          "  .venv-gpu/bin/pip install torch --index-url https://download.pytorch.org/whl/rocm<VERSION>")
    sys.exit(1)
gpu = torch.cuda.is_available()
print(f"torch {torch.__version__}, ROCm/HIP {torch.version.hip}, GPU available: {gpu}")
if gpu:
    p = torch.cuda.get_device_properties(0)
    print(f"GPU 0: {p.name}, {p.total_memory / 2**30:.0f} GiB")
if not gpu or not torch.version.hip:
    print("No ROCm GPU visible to PyTorch. Stop here and check the PyTorch install.")
    sys.exit(1)
EOF
  then
    say "setup FAILED: fix PyTorch, then run this script again"; exit 1
  fi
fi

if [ -z "${SKIP_SETUP:-}" ]; then
  say "setup: packages"
  # The two pinned versions are the ones the pipeline was tested with.
  "$PY" -m pip install -q "transformers==5.19.0" "peft==0.22.0" accelerate scikit-learn \
      scipy sentencepiece protobuf huggingface_hub pandas || { say "pip install FAILED"; exit 1; }

  say "setup: downloading models (about 25 GB)"
  "$PY" - "$ENCODER" "$LORA_SMALL" "$LORA_MID" "$LORA_LARGE" "$PROBE_MODEL" <<'EOF' || { say "download FAILED"; exit 1; }
import sys, time
from huggingface_hub import snapshot_download
for m in dict.fromkeys(sys.argv[1:]):
    t = time.time()
    snapshot_download(m, ignore_patterns=["*.h5", "*.msgpack", "*.onnx", "*.ot", "*.gguf",
                                          "original/*", "*.pt"])
    print(f"  {m} ready ({time.time() - t:.0f}s)", flush=True)
EOF
fi

# ---------------------------------------------------------------- blocks
run_block() {  # run_block <block> <cap minutes>
  local block=$1 cap=$2 rc
  say "block $block: start (cap ${cap} min)"
  timeout "${cap}m" "$PY" src/guard_launch.py "$block" "${MODEL_ARGS[@]}" $EXTRA_LAUNCH_ARGS
  rc=$?
  if [ $rc -eq 124 ]; then
    say "block $block: hit its ${cap}-min cap; unfinished jobs were stopped"
  elif [ $rc -ne 0 ] && [ "$block" != "calib" ]; then
    # Most likely cause: a job ran out of its GPU memory share. Rerun only the
    # failed jobs (finished ones are skipped) with bigger shares.
    say "block $block: some jobs failed; retrying them once with --mem-scale 1.6"
    timeout "${cap}m" "$PY" src/guard_launch.py "$block" "${MODEL_ARGS[@]}" $EXTRA_LAUNCH_ARGS \
        --mem-scale 1.6 || say "block $block: still failing; see guard/results/logs/"
  fi
  say "block $block: done"
}

run_block calib "$CALIB_MIN"
grep -h "Done in\|Error\|error" guard/results/logs/calib_*.log 2>/dev/null | sed 's/^/    /'
run_block 1 "$BLOCK1_MIN"
run_block 2 "$BLOCK2_MIN"
run_block 4 "$BLOCK4_MIN"

left=$(( FINISH_BY_MIN - $(mins) ))
if [ "$(mins)" -lt "$BLOCK3_LATEST_MIN" ] && [ "$left" -gt 20 ]; then
  cap=$(( left - 10 < BLOCK3_MIN ? left - 10 : BLOCK3_MIN ))
  run_block 3 "$cap"
else
  say "block 3 (7B LoRA) skipped: not enough time left"
fi

# ---------------------------------------------------------------- finish
say "finish: merging folds"
"$PY" src/guard_merge_runs.py | tee guard/results/merge_output.txt

say "finish: scoring against human labels"
for pred in guard/results/predictions_*.jsonl; do
  name=$(basename "$pred" .jsonl); name=${name#predictions_}
  case "$name" in baselines_*) continue ;; esac
  "$PY" src/guard_eval_gold.py --pred "$pred" --rule either \
      --gold labels/human_labels_atharv_v2.csv labels/human_labels_rater2.csv \
      --out "guard/results/gold_eval_${name}_v2humans.csv" > /dev/null || true
  "$PY" src/guard_eval_gold.py --pred "$pred" --rule both \
      --gold labels/pilot_v3/labels_atharv.csv labels/pilot_v3/labels_rater2.csv \
      --out "guard/results/gold_eval_${name}_v3pilot.csv" > /dev/null || true
done

tar czf guard_gpu_results.tgz guard/results
say "ALL DONE in $(mins) min. Results packed in $(pwd)/guard_gpu_results.tgz"
echo "Copy it to your laptop with (run on the laptop):"
echo "  scp <user>@<host>:$(pwd)/guard_gpu_results.tgz ~/Downloads/"
