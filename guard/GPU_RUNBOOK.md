# GPU sitting runbook (one 5-hour session on an AMD MI300X)

Everything runs from one script, `guard/run_on_gpu.sh`. Your job is to start it,
keep an eye on it, and copy the results off before the time is up.

**Used on 2026-12-21.** What that sitting taught us is in "Lessons" at the end.
The main one: run one job at a time, which is now the default.

## Before the sitting

- Avneh has your SSH public key and has sent you the address (`ssh user@host`).
- Ask him whether PyTorch for ROCm is installed, and if not, which ROCm version
  the machine has.

## 1 · Connect and get the code (about 5 min)

```bash
ssh user@host
git clone https://github.com/atharv146/ai-college-advice-safety-eval.git
cd ai-college-advice-safety-eval
```

## 2 · Start the run inside tmux (1 min)

tmux keeps the run going if your SSH connection drops.

```bash
tmux new -s guard
bash guard/run_on_gpu.sh 2>&1 | tee guard_run.log
```

To leave it running and disconnect: press `Ctrl-b`, then `d`.
To come back later: `ssh user@host`, then `tmux attach -t guard`.

If tmux isn't installed, use this instead and watch the log with `tail -f guard_run.log`:

```bash
nohup bash guard/run_on_gpu.sh > guard_run.log 2>&1 &
```

## 3 · What you should see

The first lines check the GPU. They should name the MI300X and show about
192 GiB. If the script stops with "PyTorch is not installed" or "No ROCm GPU
visible", PyTorch for ROCm needs installing (ask Avneh which ROCm version), then
start the script again.

After that, each step prints a line with the clock and minutes elapsed:

| Step | Expected | Cap |
|---|---|---|
| setup (packages + ~25 GB of models) | ~10–20 min | — |
| calib (each model trains briefly) | a few min | 25 min |
| block 1 (encoder + 7B probe) | | 50 min |
| block 2 (1.5B + 3B LoRA) | | 60 min |
| block 4 (generator holdout) | | 35 min |
| block 3 (7B LoRA, only if time) | | 60 min |
| finish (merge, score, pack) | ~2 min | — |

The script skips block 3 on its own if it's past minute 170, and every block
stops at its cap.

## 4 · If something goes wrong

- **A block reports failed jobs.** The script retries them once with more GPU
  memory. Each job's log is in `guard/results/logs/<job name>.log`.
- **The script stopped (crash, disconnect without tmux).** Run it again. Finished
  jobs are skipped, so it carries on from where it was.
- **Running short on time.** Press `Ctrl-c` to stop, then run the finish step by
  itself (below) so you still get results.

```bash
.venv-gpu/bin/python src/guard_merge_runs.py
tar czf guard_gpu_results.tgz guard/results
```

## 5 · Copy the results off (do this before the 5 hours end)

The script ends by printing the exact command. On your **laptop**:

```bash
scp user@host:~/ai-college-advice-safety-eval/guard_gpu_results.tgz ~/Downloads/
```

Then, in the repo on your laptop:

```bash
tar xzf ~/Downloads/guard_gpu_results.tgz
```

Anything left on the machine after the sitting may be deleted, so check the
file arrived before you log off.

## Lessons from the 2026-12-21 sitting

- **Run one job at a time.** With 4 to 7 jobs running at once, the card stalled
  for about an hour. One at a time, a fold took about 40 s (encoder), 1 min
  (1.5B), 1.5 min (3B) and just over 2 min (7B). Everything was 30-50% slower
  while someone else's job shared the GPU.
- **Watch for stalls, not only failures.** Stalled jobs never report an error. If
  no new file has appeared in `guard/results/runs/` for 10 minutes, look at the
  newest log in `guard/results/logs/`.
- **The encoder needs about 21 GB**, more than first allowed. The launcher's cap
  is now 0.12 of the card.
- **Save the model you want to keep.** The cross-validation runs save scores, not
  weights. `src/guard_train_lora.py --train-all` trains on all 840 responses and
  saves the adapter. Never score that model against the labels or the human
  raters, because it has seen all of them.
- **PyTorch may come from a container.** On this machine the work ran inside its
  own `rocm/pytorch` Docker container rather than directly on the host.
