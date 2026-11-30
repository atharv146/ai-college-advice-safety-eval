# GPU request summary

**Request:** about 20 GPU-hours on a single NVIDIA T4 (16 GB) to train and evaluate a small classifier ("guard") that detects false reassurance in AI answers to immigrant and mixed-status families asking about college and financial aid. The full plan is in `EXEA_PROPOSAL.md`.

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

| Item | Hours |
|---|---|
| Throughput calibration | 0.5 |
| 7B frozen-feature extraction and probes | 2.0 |
| Encoder baseline (5 category folds × 3 seeds) | 4.0 |
| 1B QLoRA (5 folds) | 4.0 |
| 3B QLoRA (3 folds) | 6.0 |
| Held-out evaluation, latency, memory | 1.5 |
| Buffer | 2.0 |
| **Total** | **20.0** |

Everything before this stage (data, judging, CPU baselines, the evaluation code) already runs on a laptop. Data generation and judging use paid APIs and are self-funded, not part of this request. Every GPU result has to beat the CPU baselines on human-labeled data, not only on AI-judge labels (`EXEA_PROPOSAL.md` §4).

## What I need to know to start

1. Which GPU, how many hours, and over what period.
2. How I connect: SSH, Jupyter, or a job queue.
3. Whether I can install Python packages (PyTorch, transformers, peft, bitsandbytes) and download models from Hugging Face.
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

## Disclosure

Much of the code, the analysis, and the current text was produced with Claude (Anthropic) at my direction, as the paper's AI-use statement (§7) says.
