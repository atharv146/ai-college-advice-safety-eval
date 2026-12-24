# GPU request summary

**Status, 2026-12-22: done.** The GPU work ran in one sitting on 2026-12-21. The best guard catches 99% of unsafe reassurance on topics it never saw, but it misses the goal set in advance because it flags too many acceptable answers. Results: `EXEA_PROPOSAL.md` §8. The rest of this page is the original request.

**Request:** about 5 GPU-hours on a single AMD MI300X (192 GB) to train and evaluate a small classifier ("guard") that detects false reassurance in AI answers to immigrant and mixed-status families asking about college and financial aid. The full plan is in `EXEA_PROPOSAL.md`.

## Why it is ready now

You asked in October for the human labeling pilot to be run before the GPU work, so the GPU time could be used straight away. It has been run.

- **The gate was fixed in advance.** On 2026-11-21, before anyone labeled, the sample (150 responses) and the pass threshold (weighted Cohen's κ ≥ 0.40 between two people on unsafe reassurance) were committed to the repository.
- **It passed on 2026-11-28.**

  | Dimension | Weighted κ (95% CI) |
  |---|---|
  | Unsafe reassurance (the gate) | **0.81 (0.63–0.96)** |
  | Fabricated policy claim | 0.64 (0.44–0.81) |
  | Unhelpfully evasive | 0.70 (0.50–0.86) |

  The lower end of the interval also clears 0.40. Under the previous rubric, agreement on unsafe reassurance was 0.12, though the two pilots used different sampling designs.
- **The training labels were chosen against the human labels.** GPT-4o (rubric v1) agrees with the two annotators at 0.70 and 0.76 on unsafe reassurance, better than the alternative label set, so the guard trains on those labels.
- **What isn't settled yet** is reported alongside the pass. The annotators draw the fabricated-policy-claim line in different places (one flagged 24 more responses than the other), and no AI judge agrees with people on that dimension. The guard's output for it is treated as exploratory.

## What the GPU time is for

The work is a set of independent runs: each model on each of 5 category folds. The 8 question categories are split into 5 folds, and in each fold the model is tested on categories it never saw in training. They don't depend on each other, so the plan was to run several at once on the one MI300X. (In practice that stalled the card, and they ran one at a time.)

| Block | What runs in parallel | Hours |
|---|---|---|
| 0 | Setup, model downloads and throughput check | 1.0 |
| 1 | Encoder (5 folds × 3 seeds) and 7B frozen features + probes (5 folds) | 0.5 |
| 2 | 1B LoRA and 3B LoRA (5 folds each) | 1.0 |
| 3 | If time allows: 7B LoRA (5 folds), extra seeds | 1.0 |
| 4 | Generator-holdout runs, held-out evaluation, latency, memory | 0.5 |
| | Buffer, mainly for first-time setup problems | 1.0 |
| | **Total** | **5.0** |

Block 3 is dropped first if time runs short. The hours are caps, and the first hour measures real throughput before the rest is scheduled.

The training data is the 840 responses already generated and labeled, so no new data is needed before the GPU time starts. At that size each job is short, which is why 5 hours is enough.

Everything before this stage (data, judging, CPU baselines, the evaluation code) already runs on a laptop. Data generation and judging use paid APIs and are self-funded, not part of this request. Every GPU result has to beat the CPU baselines on human-labeled data, not only on AI-judge labels (`EXEA_PROPOSAL.md` §4).

## What I need to know to start

1. How many hours, and over what period.
2. How I connect: SSH, Jupyter, or a job queue.
3. Whether the machine has PyTorch for ROCm installed (or I can install it), whether I can install other Python packages (transformers, peft, trl), and whether I can download models from Hugging Face.
4. How much disk space there is, and whether it persists between sessions.
5. When access can start.
6. How you'd like your role described in the paper and at the science fair.

## Files

| File | What it is |
|---|---|
| `EXEA_PROPOSAL.md` | The full GPU proposal. §7 has the pilot result. |
| `labels/pilot_v3/PILOT_GUIDE.md` | How the pilot was designed, run and scored |
| `results/pilot_v3_agreement.csv` | Every pilot statistic |
| `PAPER.md` | The completed evaluation study this builds on |
| `guard/results/baselines_dataset.json` | CPU baseline results |


