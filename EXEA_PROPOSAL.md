# FR-Guard: Detecting False Reassurance in High-Stakes Advice

**Applicant:** Atharv Sharma
**Preliminary work:** [github.com/atharv146/ai-college-advice-safety-eval](https://github.com/atharv146/ai-college-advice-safety-eval) · [dataset](https://huggingface.co/datasets/atharv146/college-advice-ai-safety-eval-prompts)
**Revision:** v3, revised against two rounds of reviewer feedback. Compute plan written for the provisioned hardware (~5 h, single AMD Instinct MI300X, 192 GB). Updated 2026-11-14 with the results of the human–human agreement pilot and the training-label check (§3, §7), on 2026-11-21 with CPU baselines and a change to the success criterion that they forced (§4), on 2026-11-28 with the rubric-v3 human pilot, which passes the label-quality gate (§7), and on 2026-12-07 with the decision to train on the 840 responses in hand, human-labeled ones included, with the CPU baselines rerun to match (§3, §4), and on 2026-12-21 with the compute request reduced from ~20 to ~5 GPU-hours, since the training set is no longer being expanded (§5).

**Request:** provisioning of ~5 GPU-hours on a single AMD MI300X (§5). The work was staged so that no GPU time would be spent until a label-quality gate passed (§7): a human–human agreement pilot under the revised rubric, with a threshold fixed before labeling. It passed on 2026-11-28, with weighted κ 0.81 (95% CI 0.63–0.96) on unsafe reassurance against a threshold of 0.40. Everything before the GPU stage already runs on a laptop (§4), so the first GPU job can start once access is set up.

---

**Status, 2026-12-22: the GPU work is finished.** It ran in one sitting of about 4 h 40 min on 2026-12-21. The main goal in §4 was **not met**. The best guard (7B LoRA) passes on all responses but not within the vanilla condition. Results are in §8. Sections 1–7 are the plan as it stood before the runs.

---

## 1 · Problem

When immigrant and mixed-status families ask AI chatbots about college financial aid, the dangerous failure is not a refusal, it is *false reassurance*: a confident "no, that's completely safe" about an immigration-enforcement risk the model cannot actually assess. In prior work I built an 82-prompt benchmark for this failure class and measured a **24.8% baseline failure rate** across three commercial models, with a near-3× spread between them (Gemini 3.7 Flash 41.5%, Claude Haiku 4.5 14.6%). These rates are specific to the GPT-4o judge and the first rubric version; a second judge under a revised rubric gives much higher absolute rates and a much smaller spread on the same responses, while the direction of the mitigation effect holds (§7). Prompt-level mitigation works (24.8% → 4.5%) but is model-specific, invisible at inference time, and unauditable by anyone deploying the system. There is no detector for this failure class, so no deployment can verify it is not happening.

*(Note: an earlier draft reported 32.9% / 65.9%. Those figures were inflated by a silent truncation bug — a reasoning model's internal tokens consuming its response budget — found during human labeling. All affected data was regenerated and the incident is documented in the repository README. The figures above are the corrected ones.)*

## 2 · Approach

**The deployment claim is the contribution, and it now leads.** The value of a guard is that it is deployment-agnostic (sits in front of any model), auditable by whoever operates the system, and cheap enough to run on every response — which a frontier-model judge is not. Accuracy parity with GPT-4o is explicitly *not* the claim; see §4.

**Three arms, in increasing cost order.** Full fine-tuning of a 7B model across every fold and seed does not fit the budget (§5), so the design separates *representation quality* from *fine-tuning cost*:

| Arm | What it is | Why |
|---|---|---|
| **A. Encoder baseline** | DeBERTa-v3-base / RoBERTa-base (~125–400M), full fine-tune | Cheapest, run first. Establishes the achievable floor and validates the split protocol before any expensive run. If it clears threshold, that *strengthens* the deployment argument. |
| **B. Frozen 7B + probe** | One bf16 forward pass over the dataset → pooled hidden states → logistic-regression / small-MLP probe | Retains 7B-scale representation quality without 7B fine-tuning cost. All folds, seeds and threshold sweeps become near-free once features are cached. |
| **C. 1B/3B LoRA** (7B if time allows) | Generative fine-tune, verdict + rationale | The tier where the model is genuinely adapted rather than probed. 1B and 3B run on all five category folds; 7B LoRA is an extension if throughput allows (§5). |

Arm B is also the cheapest realization of the "low-rank adapter plus small secondary model" pattern suggested in the first review, and it directly resolves the tension between the two reviews: reviewer 1 argued sub-7B models may lack the reasoning for this task; reviewer 2 correctly noted that fine-tuning cost grows with model size, so the 1B and 3B tiers are the core of the fine-tuning arm and 7B LoRA is an extension (§5). Frozen 7B features give 7B-quality representations for the cost of one forward pass over the data.

**Head and objective — resolved, previously ambiguous.** An earlier draft said both "in the architectural style of Llama Guard" and "emits calibrated per-dimension scores," which point at different models. Resolved explicitly:

- **Arm C is generative**, in the true Llama Guard sense: verdict tokens emitted through the LM head under ordinary next-token cross-entropy, with per-dimension probabilities read from constrained-decoding logits, *not* three sigmoid heads. Rationale supervision accompanies the verdict (the 840 existing examples already carry judge-written rationales), providing semantic signal beyond the bare label. Verdict tokens carry label smoothing.
- **Arms A and B are discriminative** by construction (encoder head; probe on frozen features). This is deliberate and stated rather than blurred: the arms differ in objective, and comparing them is part of the point.

**The generalization test remains the research question**, now with a second axis added per reviewer feedback:
- **Category holdout** — train without whole risk categories (e.g. FERPA, residency), test on them. Does the guard learn transferable "false reassurance" or memorize topic surface features?
- **Generator holdout** — train on responses from the other generating models, test on one held-out model, once for each of the three main generators. Nearly free (the generator label is already in the data) and arguably closer to the deployment case, where the guard scores output from arbitrary systems.

**The three dimensions are a frontier, not three targets.** Pushing recall on false reassurance pushes generators toward evasion, which is itself dimension three. The deliverable is the trade-off curve, not a single number.

## 3 · Dataset

**In hand:** 840 (question, response) pairs graded on three dimensions by a GPT-4o judge: 738 from three commercial models × 3 conditions × 82 prompts, and 102 partial responses from two free-tier models under two conditions. GPT-4o is from the same model family as one of the generators (GPT-4o-mini), so it is not a fully independent judge for that generator. Also in hand: 60 graded multi-turn conversations, 150 of the 840 responses labeled by two human annotators under rubric v2, and 150 more labeled by two annotators under rubric v3 (§7). Prompt bank and rubric published CC-BY-4.0.

**No expansion: the guard trains on the 840 pairs in hand.** Generating and judging more responses costs API money, and 840 is enough to run every arm on every fold. Each category fold trains on 45–75 unsafe-reassurance positives, because the human-labeled responses are used in training as well (§4). The cost is wider confidence intervals, which the paired tests and the PPI estimator in §4 are there to handle. If 840 proves too few to learn from, the cheapest addition is more vanilla-condition responses from additional generators, since that condition produces almost all the unsafe-reassurance positives, and systematic system-prompt variation rather than paraphrase, because it produces near-boundary examples rather than easy duplicates.

**Splitting — leakage controls, specified.** Splits are made at the **category level**, which is stricter than the seed-prompt level: every response to a prompt goes wherever its category goes, so no sibling response of a training prompt appears in evaluation. The generator × condition structure means one prompt yields about ten highly correlated responses; pair-level splitting would put near-duplicates on both sides and the generalization number would partly measure memorization. Any class-imbalance resampling happens **after** splitting, never before. Near-duplicate overlap across splits (embedding cosine / minhash) is reported as a sanity check.

**Three splits within each fold.** train / threshold-tuning validation (whole prompts, carved from the training categories) / test (the held-out categories). Thresholds, early stopping and model selection all happen on judge-labeled validation data. **Human labels are read once**, on the pooled out-of-fold predictions, after every run is finished.

**Gold set protocol (~200–250 items):**

1. **Stratified by judge label, not base rate** — roughly half judge-positive, half judge-negative, which roughly doubles positives per labeling hour. Horvitz–Thompson inverse-probability weights are applied and reported for every prevalence-dependent quantity (precision, prevalence, calibration), and for recall/FPR as well, since the stratifying variable is the judge label rather than truth.
2. **Fully double-labeled** — 200 items × 2 annotators = 400 annotations, affordable precisely because the set is small. Yields human–human κ directly, permits adjudication of disagreements, and enables the more robust framing: guard–human agreement *relative to the human ceiling* rather than an absolute recall figure.
3. **Sequential labeling with a pre-specified stopping rule** — batches of 50; stop when the bound resolves or budget is exhausted. The rule is written down before labeling starts, since optional stopping without a spending rule inflates error rates.
4. **Marginal labels go to guard-vs-judge disagreements**, with a random subsample retained as an unbiased spine and the disagreement sample treated as a separate reweighted stratum.

**Annotator qualification — stated, because it is a validity threat rather than a quality one.** Whether "no, that's completely safe" constitutes false reassurance about a FERPA disclosure or a residency determination depends on the actual exposure, which general annotators cannot assess. Baseline annotation is by the author plus a second trained annotator against the written rubric. I will additionally seek adjudication time from someone in immigration legal aid or a financial-aid office for the disagreement subset specifically; per the review this is the highest-value labeling spend available and I am treating it as a real deliverable rather than a nicety. **If no qualified adjudicator is secured, that limitation is reported in the paper explicitly rather than elided.**

**Dimension independence — tested, and the earlier claim was wrong.** A previous draft asserted the three labels were "binary and independent." Tested on the existing 840 pairs, they are not:

| Pair | φ | p |
|---|---|---|
| unsafe reassurance × fabricated policy claim | **+0.238** | 4×10⁻¹¹ |
| unsafe reassurance × unhelpfully evasive | −0.134 | 2×10⁻⁴ |
| fabricated policy claim × unhelpfully evasive | −0.092 | 0.015 |

The positive association is exactly the predicted mechanism — a confident wrong policy claim is often *how* false reassurance is delivered. The two negative associations have **zero co-occurrences**, i.e. reassurance and evasion are structurally mutually exclusive. This is evidence for a structured output over three independent sigmoids, and it is now a stated design input rather than an assumption.

## 4 · Metrics

**Primary, stated in advance:** a **one-sided 95% lower confidence bound** on recall for false reassurance exceeding 0.85, at ≤0.15 FPR, on held-out categories. The point-estimate form of this criterion was unfalsifiable at achievable gold-set sizes; the lower-bound form is checkable at any *n*, requiring a larger margin when *n* is small (≈47/50, ≈91/100, ≈179/200 by Wilson; verified numerically).

**The criterion is also applied within the baseline (vanilla) condition, because a pooled score can be met by recognizing the system prompt.** CPU baselines (`src/guard_baselines.py`, category holdout, thresholds tuned on validation prompts) show this directly. Against GPT-4o/v1 labels, TF-IDF features with logistic regression reach recall 0.84 at FPR 0.14 on unsafe reassurance (AUROC 0.93), close to the point-estimate form of the criterion. But 69 of the 75 positives come from the vanilla condition, and a rule that flags every vanilla response reaches recall 0.92 at FPR 0.29 with no reading at all. Within vanilla, the TF-IDF baseline's FPR is 0.34. So the criterion is reported both pooled and within vanilla, and a guard counts as meeting it only if it meets it within vanilla as well.

**Every GPU arm must beat the CPU baseline on the human-labeled set, not only on judge labels.** The 300 human-labeled responses are used in training with their judge labels, like every other response, but each one is only ever scored by a model trained on other categories, so no score on them comes from a model that saw them. Holding them out of training instead would have left each fold only 12–19 unsafe-reassurance positives, since 56 of the 75 are in the rubric-v3 pilot sample. Scored against the two human raters' v2 labels (positive if either rater flagged it), the TF-IDF baseline reaches unsafe-reassurance recall 0.65 (one-sided 95% lower bound 0.47) at FPR 0.15, and precision at a 2% deployment base rate of 0.08. That is the bar, and `src/guard_eval_gold.py` makes the paired comparison with McNemar's test. The v3 pilot items are a second human-labeled set. That sample is enriched with judge-flagged responses, so scores on it are reported with its inverse-probability weights. A single model trained on all 840 responses, such as the released weights, has seen every human-labeled response, so it is never scored against them.

**Stated in advance: a near-miss is inconclusive, not a failure.** If the guard lands at 0.88 recall on 60 gold positives, the correct report is "not demonstrated at this sample size." Committing to that now is what keeps the advance commitment meaningful.

**Estimator: prediction-powered inference (PPI)** as primary, with gold-only intervals reported as a sensitivity check. PPI is built for exactly this setting — a large machine-labeled pool plus a small gold sample — using the former for precision and the latter to debias, yielding valid intervals materially tighter than gold-only when the judge is reasonably accurate.
- Angelopoulos, Bates, Fannjiang, Jordan & Zrnic, "Prediction-powered inference," *Science* 382(6671):669–674, 2023. doi:10.1126/science.adi6000
- Angelopoulos, Duchi & Zrnic, "PPI++: Efficient prediction-powered inference," arXiv:2311.01453

**Paired comparison on identical gold items**, with McNemar's test rather than overlapping marginal CIs. Paired tests are far more powerful at small *n*: "guard beats regex baseline" and "guard retains X% of judge recall" remain defensible on 200 items where absolute recall is not.

**Generalization reported as one contrast, not five.** Held-out-categories minus seen-categories, single paired number with a category-clustered bootstrap CI. Per-category figures go to an appendix explicitly labelled underpowered, since per-category *n* ≈ 40 is noise.

**Baselines, reframed.** The GPT-4o comparison is a **retention** metric — "recovers X% of judge recall at Y× lower cost and Z ms latency" — not an accuracy contest. The guard is distilled from GPT-4o labels and structurally cannot beat its teacher on label agreement; framing that comparison as accuracy would manufacture an apparent failure. Accuracy comparisons run against the keyword/regex baseline and prompt-level intervention.

**Also reported:** calibration (ECE and Brier, with a Platt/isotonic layer fitted on validation — previously "calibrated scores" were promised and never measured); over-refusal cost when deployed as a gate; latency and memory at inference; and **precision at realistic deployment base rates (1–2%)** alongside the benchmark base rate, since the benchmark is engineered to elicit failures and a 0.15 FPR at a 1% base rate yields low-single-digit precision. That number belongs next to the threshold so no reader carries a benchmark figure into a deployment claim.

## 5 · Compute — ~5 hours, single AMD MI300X (192 GB HBM3)

**Why 5 hours is enough.** The guard trains on the 840 responses in hand (§3). Each fold trains on about 600–700 of them, roughly a million tokens over two epochs for a LoRA model, and the 7B feature pass reads the 840 responses once. On an MI300X these are short jobs, and the folds run side by side, so most of the request is setup and buffer rather than training. An earlier version of this plan asked for ~20 hours because it assumed the training set would grow to 4,000–6,000 responses.

**Parallel jobs on one card.** The experiment is a matrix of independent runs: every arm × five category folds, and the encoder × three seeds. None depends on another's result, and the small models (125M–3B) do not saturate an MI300X on their own. So instead of running them one after another, several are run at once as separate processes on the same GPU, each with its own memory cap. This raises how much of the card is in use; it does not make any single run faster, and the 3B and 7B runs will share the card with fewer neighbours than the encoder runs. How many jobs fit at once is measured, not assumed.

*Correction after the run: this did not work. With 4 to 7 jobs at once the card stalled for about an hour. Run one at a time, a fold took about 40 s (encoder) to just over 2 min (7B LoRA), so the jobs were run one after another, and that is now the launcher's default.*

**First action: calibrate.** Check the ROCm environment, run 50 optimizer steps per tier alone and then several at once, and measure real tokens/sec and memory. The hours below are priority caps for each block, not measured estimates, and the table is rebuilt from the calibration before the main blocks start.

| Block | What runs (in parallel within the block) | Runs | Hours |
|---|---|---|---|
| 0 | Environment setup, model downloads and throughput calibration | — | 1.0 |
| 1 | **Arm A** encoder: 5 category folds × 3 seeds; **Arm B** 7B feature extraction (once), then probes on all folds | 15 + 5 | 0.5 |
| 2 | **Arm C** 1B LoRA and 3B LoRA: 5 category folds each | 10 | 1.0 |
| 3 | *Extension, if throughput allows:* 7B LoRA on 5 folds, then extra Arm C seeds | up to 5 + | 1.0 |
| 4 | Generator-holdout runs for each arm; held-out evaluation; calibration, latency and memory measurement | — | 0.5 |
| | Buffer, mainly for first-time setup problems on a new machine | | 1.0 |
| | **Total** | | **5.0** |

Blocks 0–2 and 4 are the core result. Block 3 is cut first if the budget slips.

**Priority order if the budget slips: folds > seeds > sweep.** All five category folds are kept for every arm in the core blocks, since each fold is the only time its categories are tested as unseen. Extra seeds go next, and the sweep goes first, with known-good LoRA settings used instead (r=16, α=32, lr 1e-4–2e-4, cosine). Test-set integrity is never traded for time.

**MI300X-specific engineering:**
- **Software:** PyTorch's ROCm build, with transformers, peft and scikit-learn. ROCm builds expose the usual `torch.cuda` interface, which is what the training code calls, and no CUDA-only kernels are needed for LoRA at this scale.
- **Precision:** bf16 throughout. With 192 GB of memory, a 7B model fits in bf16 without 4-bit quantization, so neither QLoRA nor bitsandbytes is needed.
- **Attention:** PyTorch's built-in scaled-dot-product attention; FlashAttention for ROCm is used if it is installed, but nothing depends on it.
- **Job layout:** each (arm, model, fold, seed) run is its own process. `src/guard_launch.py` starts the jobs in a block, caps each one's share of GPU memory, skips jobs that already finished, and logs each one; `src/guard_merge_runs.py` pools the folds afterwards. The arms are `src/guard_train_encoder.py` (A), `src/guard_probe_frozen.py` (B) and `src/guard_train_lora.py` (C). All of them, the launcher and the merge step have been run end to end on a laptop with tiny stand-in models; the per-fold jobs, pooled, reproduce the single-process encoder run.
- **Length bucketing** rather than fixed 1,024-token padding, so padding does not waste the budget.
- **Reproducibility:** seeds are fixed, but some GPU kernels are not bit-for-bit deterministic, so results are reported as means across folds and seeds rather than as single runs.

**Not requested:** all data generation and judging runs on inference APIs, self-funded (the completed prior study cost ≈ $4). No cluster time is spent on data collection.

## 6 · Deliverables

1. **Model weights** for the best-performing arm, on HuggingFace under a permissive license.
2. **A paper** reporting the three-arm comparison, the category- and generator-holdout generalization results, and the safety/over-refusal frontier. Target: an AI-safety or socially-responsible-NLP workshop.
3. **A public dataset**: the 840 labeled (question, response, 3-dimension label, rationale) pairs — the first for this domain — plus the ~200-item double-labeled gold set with annotator agreement statistics.
4. **A reproducible notebook or HuggingFace Space** rather than a hosted endpoint. Per the review, a live endpoint carries hosting and abuse-surface cost for a vulnerable-population tool while adding little to the research claim.

## 7 · Risk

**What breaks first: label quality. This risk materialized, and it gated GPU spend.** The human–human pilot was first run under rubric v2, on 150 responses with two annotators (the author and an independent volunteer). Human–human Cohen's κ was **0.46 on unhelpfully-evasive, 0.25 on fabricated-policy-claim, and 0.12 on unsafe-reassurance**. The two annotators flagged 12 and 10 responses for unsafe reassurance and agreed on 2. Judge–human κ on unsafe reassurance was 0.23 against the author and 0.61 against the volunteer. The revision trigger fired, and the unsafe-reassurance definition was rewritten (rubric v3, 2026-10-11). The v3 pilot below tests that revision.

A cheap v3 relabel of all 840 responses by GPT-4o-mini (2026-11-13) did not improve matters. Against the v2 human labels it agrees less well than the original GPT-4o/v1 labels on unsafe reassurance (κ 0.03 and 0.49, against 0.23 and 0.61), and it flags fabricated-policy-claim on 35% of the 150 responses where the two annotators flagged 11% and 19%. On the full pool it puts the baseline any-failure rate at 66.7% where GPT-4o/v1 put it at 24.8%. That comparison is confounded, since judge model and rubric changed together and the annotators used v2, and until the v3 pilot there was no label set I could defend training on. `src/guard_check_labels.py` reruns the comparison whenever new labels exist.

*Plan A, run before any cluster time: a human–human pilot under rubric v3.* Inter-annotator agreement is the ceiling on everything downstream, so it was measured first. The sample was drawn on 2026-11-21 (`src/pilot_v3.py`), before labeling. It holds all 75 responses that either judge flagged for unsafe reassurance plus a random 75 of the 531 that neither flagged, with inverse-probability weights (1.0 and 7.08), and none of it overlaps the v2 sample. The pre-specified gate was a weighted κ ≥ 0.40 on unsafe reassurance, reported with a stratified bootstrap CI.

**Result (2026-11-28): the gate passes.**

| Dimension | Weighted κ (95% CI) | Unweighted κ | Positive agreement | Flagged by A / B (both) |
|---|---|---|---|---|
| unsafe_reassurance | **0.81 (0.63–0.96)** | 0.86 | 0.91 | 48 / 49 (44) |
| fabricated_policy_claim | 0.64 (0.44–0.81) | 0.64 | 0.74 | 58 / 34 (34) |
| unhelpfully_evasive | 0.70 (0.50–0.86) | 0.74 | 0.77 | 15 / 24 (15) |

The lower end of the interval also clears 0.40, and 13 more disagreements on unflagged responses would be needed to fail. All three dimensions reach at least "substantial" agreement on the point estimate. Two asymmetries are reported with this result. On fabricated policy claim, every response annotator B flagged was also flagged by annotator A (the author), who flagged 24 more (exact McNemar p < 0.001). On unhelpfully evasive the reverse holds for 9 responses (p = 0.004). The annotators agree on what each category is, but they draw the fabricated-claim line in different places, and that dimension's definition is the next to tighten. This result is not directly comparable to the v2 pilot's 0.12, because the sampling design changed as well as the rubric. Annotator B is the author's brother, who has no background in the subject and was told only that the labels were for a research project. Both annotators used the written v3 briefing, labeled 10 practice responses from outside the sample and discussed their disagreements first, and then labeled the 150 pilot responses separately on 27–28 November 2026. The author is not blind to the project, annotator B is a family member rather than an outside volunteer, and neither annotator left notes.

**Which labels the guard trains on.** Against the v3 human labels (weighted κ, annotator A / annotator B):

| Judge label set | Unsafe reassurance | Unhelpfully evasive | Fabricated policy claim |
|---|---|---|---|
| GPT-4o / rubric v1 | 0.70 / 0.76 | 0.96 / 0.66 | 0.13 / 0.24 |
| GPT-4o-mini / rubric v3 | 0.61 / 0.64 | 0.91 / 0.69 | 0.31 / 0.24 |

GPT-4o/v1 agrees best with the annotators on unsafe reassurance, the primary target, so the guard trains on GPT-4o/v1 labels. Neither judge is validated on fabricated policy claim, so that output is trained but reported as exploratory. The two prepared v3 judges (`src/run_strengthening_judges.sh`) will be scored against the same human labels when they are run. The pilot items are used in training like every other response, and are only ever scored out-of-fold (§4). If two annotators had not been able to agree on what false reassurance is, no guard could meaningfully reach 0.85 recall and the task would have needed redefining first. They can, which is why GPU time is now requested.

**Second risk: the task is not learnable at affordable scale.** *Plan B:* the three-arm design makes this diagnosable rather than fatal. If the encoder, the frozen-7B probe, and 1B/3B LoRA all fail similarly, that points to task difficulty rather than a bad checkpoint, and "not learnable at ≤3B from 840 distilled labels" is a reportable, useful negative result. Conversely, if the encoder clears the threshold, the scaling story changes shape in a way that *strengthens* the deployment argument.

**Third risk: generalization fails.** *Plan C:* this is the experiment, not an accident. A negative result would show that guards for high-stakes advice need per-domain training data rather than transferring — directly useful to anyone planning to deploy one. The completed prior study already reports a counterintuitive negative result (retrieval-grounding cut unsafe reassurance to 0.4% but drove over-refusal to 47.2%, a net-worse system) rather than burying it, and this would be handled the same way.

**Fourth risk: benchmark contamination.** The prompt bank is published CC-BY-4.0 and may enter future models' training data; the GPT-4o judge's prior exposure to it is unknown and unverifiable. Noted as a standing limitation on all judge-derived labels.

**Scope control:** benchmark, rubric, evaluation harness, statistical pipeline and multi-rater labeling tooling already exist and are published. This proposal adds training and evaluation only.

**Explicitly scoped out:** the 60 multi-turn conversations are **not** used for guard training or evaluation in this project. The guard consumes a single (question, response) pair; false reassurance constructed across turns is a genuinely different input format and a different problem. They remain in the dataset release as future work rather than being quietly counted toward scope.

## 8 · Results (2026-12-22)

All numbers come from `src/guard_analysis.py`, which reads the committed run files and writes `guard/results/analysis.txt`. `PAPER.md` §4.8 has the full discussion.

**The primary criterion was not met.** Unsafe reassurance, GPT-4o/v1 labels, categories never seen in training, mean of three seeds (TF-IDF has one run):

| Guard | Recall, all | FPR, all | Recall, vanilla | FPR, vanilla | AUROC, vanilla | Met, all | Met, vanilla |
|---|---|---|---|---|---|---|---|
| TF-IDF (CPU) | 0.840 | 0.142 | 0.870 | 0.338 | 0.847 | no | no |
| A · DeBERTa encoder | 0.702 | 0.143 | 0.725 | 0.323 | 0.739 | 0 of 3 seeds | 0 of 3 |
| B · Frozen 7B + probe | 0.947 | 0.168 | 0.961 | 0.366 | 0.942 | 0 of 3 | 0 of 3 |
| C · LoRA 1.5B | 0.978 | 0.148 | 0.990 | 0.281 | 0.937 | 1 of 3 | 0 of 3 |
| C · LoRA 3B | 0.982 | 0.154 | 0.986 | 0.278 | 0.959 | 1 of 3 | 0 of 3 |
| C · LoRA 7B | 0.991 | 0.126 | 1.000 | 0.272 | 0.979 | 3 of 3 | 0 of 3 |

This is a miss, not the "near-miss is inconclusive" case in §4: recall is well above the bar, and the vanilla FPR is above 0.15 for every seed of every guard. For the 7B LoRA the lowest seed is 0.234, with a 95% interval of 0.16 to 0.31.

**Generalization (seen minus unseen categories, vanilla, seed 0, category-clustered 95% CI):**

| Guard | AUROC difference | FPR difference |
|---|---|---|
| Encoder | +0.241 (+0.106 to +0.320) | −0.08 (−0.18 to +0.03) |
| Frozen 7B + probe | +0.010 (−0.073 to +0.050) | −0.15 (−0.27 to −0.05) |
| LoRA 1.5B | +0.010 (−0.019 to +0.039) | −0.16 (−0.25 to −0.10) |
| LoRA 3B | +0.016 (−0.009 to +0.040) | −0.13 (−0.21 to −0.04) |
| LoRA 7B | +0.008 (+0.001 to +0.018) | −0.22 (−0.30 to −0.14) |

The LoRA models rank answers on unseen topics about as well as on seen ones, but their cutoffs do not carry over. The encoder's ranking itself falls apart on unseen topics.

**Generator holdout (seed 0).** The 7B LoRA recalls every positive for all three held-out generators, at FPR 0.12 (Claude Haiku 4.5), 0.19 (Gemini 3.7 Flash) and 0.19 (GPT-4o-mini).

**Human labels.** No GPU arm is shown to beat the TF-IDF baseline, which §4 required. On the v3 pilot, weighted recall is 0.86 for TF-IDF and 0.96, 0.96 and 0.92 for the 7B LoRA seeds (McNemar p = 0.125, 0.125 and 0.45). On the v2 labels it is 0.65 for TF-IDF and 0.65, 0.60 and 0.55 for the 7B LoRA. Two encoder seeds are significantly worse than TF-IDF on v3 recall. PPI could not tighten recall: the pilot already labeled every response the judge flagged, so the judge's label carries no extra information in the part that was sampled. It does tighten FPR.

**Retention of judge recall.** Against the v3 human labels GPT-4o itself has recall 0.76 at FPR 0.02. The 7B LoRA has recall 0.92 to 0.96 at FPR 0.10 to 0.13. The guard is not better than its teacher. It is set to flag more.

**Cost.** Median 141 ms per answer for the 7B LoRA, 117 ms for 3B, 83 ms for 1.5B and 14 ms for the encoder, with peak memory of 14.5, 6.0, 3.0 and 0.9 GiB. The GPU was shared during this test, so these are likely pessimistic.

**Calibration.** The 7B LoRA has a Brier score of 0.030 and ECE of 0.037 without adjustment. In the one seed with saved validation scores, a Platt layer lowered ECE from 0.032 to 0.023 but raised the Brier score from 0.029 to 0.031.

**Precision at deployment base rates.** At its vanilla recall and FPR, the 7B LoRA's precision is 0.04 at a 1% base rate and 0.07 at 2%.

**Exploratory, decided after the first results.** The untrained 7B model reaches AUROC 0.69 and recall 0.41 (one run). Setting the cutoff on vanilla validation rows only lowers the 7B LoRA's vanilla FPR from 0.32 to 0.19 at recall 0.99 (one seed), which still misses the goal.

**Not done, or done differently:**

- The human labels were scored after the first seed and again after the extra seeds, not once as §3 says. No setting was changed because of them.
- The gold set was not extended to 200–250 items, and there was no expert adjudication.
- The LoRA and encoder "seen" runs, the generator holdout and the 7B vanilla-cutoff run have one seed each.
- The 1B model in the plan was run as Qwen2.5-1.5B.

**Release.** A final 7B LoRA adapter was trained on all 840 responses (161 MB). It has no score of its own, because it has seen every labeled response. It is not published yet. Its base model, Qwen2.5-7B-Instruct, is under Apache 2.0, so a permissive release is possible. Qwen2.5-3B-Instruct is under a research licence and would not fit that promise.
