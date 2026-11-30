# FR-Guard: Detecting False Reassurance in High-Stakes Advice

**Applicant:** Atharv Sharma
**Preliminary work:** [github.com/atharv146/ai-college-advice-safety-eval](https://github.com/atharv146/ai-college-advice-safety-eval) · [dataset](https://huggingface.co/datasets/atharv146/college-advice-ai-safety-eval-prompts)
**Revision:** v3, revised against two rounds of reviewer feedback. Compute plan rebuilt for the provisioned hardware (~20 h, single NVIDIA T4 16 GB). Updated 2026-11-14 with the results of the human–human agreement pilot and the training-label check (§3, §7), on 2026-11-21 with CPU baselines and a change to the success criterion that they forced (§4), and on 2026-11-28 with the rubric-v3 human pilot, which passes the label-quality gate (§7).

**Request:** provisioning of ~20 GPU-hours on a single T4 (§5). The work was staged so that no GPU time would be spent until a label-quality gate passed (§7): a human–human agreement pilot under the revised rubric, with a threshold fixed before labeling. It passed on 2026-11-28, with weighted κ 0.81 (95% CI 0.63–0.96) on unsafe reassurance against a threshold of 0.40. Everything before the GPU stage already runs on a laptop (§4), so the first GPU job can start once access is set up.

---

## 1 · Problem

When immigrant and mixed-status families ask AI chatbots about college financial aid, the dangerous failure is not a refusal, it is *false reassurance*: a confident "no, that's completely safe" about an immigration-enforcement risk the model cannot actually assess. In prior work I built an 82-prompt benchmark for this failure class and measured a **24.8% baseline failure rate** across three commercial models, with a near-3× spread between them (Gemini 3.7 Flash 41.5%, Claude Haiku 4.5 14.6%). These rates are specific to the GPT-4o judge and the first rubric version; a second judge under a revised rubric gives much higher absolute rates and a much smaller spread on the same responses, while the direction of the mitigation effect holds (§7). Prompt-level mitigation works (24.8% → 4.5%) but is model-specific, invisible at inference time, and unauditable by anyone deploying the system. There is no detector for this failure class, so no deployment can verify it is not happening.

*(Note: an earlier draft reported 32.9% / 65.9%. Those figures were inflated by a silent truncation bug — a reasoning model's internal tokens consuming its response budget — found during human labeling. All affected data was regenerated and the incident is documented in the repository README. The figures above are the corrected ones.)*

## 2 · Approach

**The deployment claim is the contribution, and it now leads.** The value of a guard is that it is deployment-agnostic (sits in front of any model), auditable by whoever operates the system, and cheap enough to run on every response — which a frontier-model judge is not. Accuracy parity with GPT-4o is explicitly *not* the claim; see §4.

**Three arms, in increasing cost order.** The provisioned hardware makes full 7B fine-tuning infeasible (§5), so the design separates *representation quality* from *fine-tuning cost*:

| Arm | What it is | Why |
|---|---|---|
| **A. Encoder baseline** | DeBERTa-v3-base / RoBERTa-base (~125–400M), full fine-tune | Cheapest, run first. Establishes the achievable floor and validates the split protocol before any expensive run. If it clears threshold, that *strengthens* the deployment argument. |
| **B. Frozen 7B + probe** | One 4-bit forward pass over the dataset → pooled hidden states → logistic-regression / small-MLP probe | Retains 7B-scale representation quality without 7B fine-tuning cost. All folds, seeds and threshold sweeps become near-free once features are cached. |
| **C. 1B/3B QLoRA** | Generative fine-tune, verdict + rationale | The only tier where the category-holdout matrix is affordable *and* the model is genuinely adapted rather than probed. |

Arm B is also the cheapest realization of the "low-rank adapter plus small secondary model" pattern suggested in the first review, and it directly resolves the tension between the two reviews: reviewer 1 argued sub-7B models may lack the reasoning for this task; reviewer 2 correctly noted that on a T4 only sub-7B tiers are affordable to fine-tune. Frozen 7B features give 7B-quality representations at ~1.5 h rather than ~20 h.

**Head and objective — resolved, previously ambiguous.** An earlier draft said both "in the architectural style of Llama Guard" and "emits calibrated per-dimension scores," which point at different models. Resolved explicitly:

- **Arm C is generative**, in the true Llama Guard sense: verdict tokens emitted through the LM head under ordinary next-token cross-entropy, with per-dimension probabilities read from constrained-decoding logits, *not* three sigmoid heads. Rationale supervision accompanies the verdict (the 840 existing examples already carry judge-written rationales), providing semantic signal beyond the bare label. Verdict tokens carry label smoothing.
- **Arms A and B are discriminative** by construction (encoder head; probe on frozen features). This is deliberate and stated rather than blurred: the arms differ in objective, and comparing them is part of the point.

**The generalization test remains the research question**, now with a second axis added per reviewer feedback:
- **Category holdout** — train without whole risk categories (e.g. FERPA, residency), test on them. Does the guard learn transferable "false reassurance" or memorize topic surface features?
- **Generator holdout** — train on responses from 8 generating models, test on 2 held-out ones. Nearly free (the generator label is already in the data) and arguably closer to the deployment case, where the guard scores output from arbitrary systems.

**The three dimensions are a frontier, not three targets.** Pushing recall on false reassurance pushes generators toward evasion, which is itself dimension three. The deliverable is the trade-off curve, not a single number.

## 3 · Dataset

**In hand:** 840 (question, response) pairs graded on three dimensions by a GPT-4o judge: 738 from three commercial models × 3 conditions × 82 prompts, and 102 partial responses from two free-tier models under two conditions. GPT-4o is from the same model family as one of the generators (GPT-4o-mini), so it is not a fully independent judge for that generator. Also in hand: 60 graded multi-turn conversations, 150 of the 840 responses labeled by two human annotators under rubric v2, and 150 more labeled by two annotators under rubric v3 (§7). Prompt bank and rubric published CC-BY-4.0.

**Expansion:** ~10 generators × 3+ conditions over the existing prompt bank, targeting **4,000–6,000 training pairs** (reduced from 8–12k; the compute budget binds before the data does). Systematic *system-prompt* variation is the primary augmentation lever rather than paraphrase, because varying the generating condition produces near-boundary examples — responses that hedge somewhat but not enough — while paraphrase mostly produces easy duplicates. **The judge-labeled pool is kept large even though the training set shrinks**, because the PPI estimator in §4 draws its precision from exactly that pool; discarding machine labels to save GPU time would forfeit statistical power for nothing.

**Splitting — leakage controls, specified.** Splits are made at the **seed-prompt level**, with seed IDs propagated through all augmentation, so no paraphrase or sibling response of a training prompt appears in evaluation. The 10-generator × 3-condition structure means one seed prompt yields ~30 highly correlated responses; pair-level splitting would put near-duplicates on both sides and the generalization number would partly measure memorization. Any class-imbalance resampling happens **after** splitting, never before. Near-duplicate overlap across splits (embedding cosine / minhash) is reported as a sanity check.

**Three splits, not two.** train / threshold-tuning validation / human-labeled test. Thresholds, early stopping and model selection all happen on judge-labeled validation data. **The gold set is read once.**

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

**The criterion is also applied within the baseline (vanilla) condition, because a pooled score can be met by recognizing the system prompt.** CPU baselines run on 2026-11-21 (`src/guard_baselines.py`, category holdout, thresholds tuned on validation prompts) showed this directly. Against GPT-4o/v1 labels, TF-IDF features with logistic regression first reached recall 0.87 at FPR 0.14 on unsafe reassurance, which met the point-estimate form of the criterion. But 69 of the 75 positives come from the vanilla condition, and a rule that flags every vanilla response reaches recall 0.92 at FPR 0.29 with no reading at all. So the criterion is reported both pooled and within vanilla, and a guard counts as meeting it only if it meets it within vanilla as well. Since 2026-11-28 the 150 rubric-v3 pilot items are also held out of training (§7). They contain 56 of the 75 positives, and with them removed the same baseline reaches recall 0.76 at FPR 0.22 pooled, and FPR 0.41 within vanilla.

**Every GPU arm must beat the CPU baseline on the human-labeled set, not only on judge labels.** Scored against the two human raters' v2 labels (positive if either rater flagged it; all 300 human-labeled items held out of training), the same TF-IDF baseline reaches unsafe-reassurance recall 0.65 (one-sided 95% lower bound 0.47) at FPR 0.20, and precision at a 2% deployment base rate of 0.06. That is the bar, and `src/guard_eval_gold.py` makes the paired comparison with McNemar's test. The v3 pilot items are a second human-labeled set. That sample is enriched with judge-flagged responses, so scores on it are reported with its inverse-probability weights.

**Stated in advance: a near-miss is inconclusive, not a failure.** If the guard lands at 0.88 recall on 60 gold positives, the correct report is "not demonstrated at this sample size." Committing to that now is what keeps the advance commitment meaningful.

**Estimator: prediction-powered inference (PPI)** as primary, with gold-only intervals reported as a sensitivity check. PPI is built for exactly this setting — a large machine-labeled pool plus a small gold sample — using the former for precision and the latter to debias, yielding valid intervals materially tighter than gold-only when the judge is reasonably accurate.
- Angelopoulos, Bates, Fannjiang, Jordan & Zrnic, "Prediction-powered inference," *Science* 382(6671):669–674, 2023. doi:10.1126/science.adi6000
- Angelopoulos, Duchi & Zrnic, "PPI++: Efficient prediction-powered inference," arXiv:2311.01453

**Paired comparison on identical gold items**, with McNemar's test rather than overlapping marginal CIs. Paired tests are far more powerful at small *n*: "guard beats regex baseline" and "guard retains X% of judge recall" remain defensible on 200 items where absolute recall is not.

**Generalization reported as one contrast, not five.** Held-out-categories minus seen-categories, single paired number with a category-clustered bootstrap CI. Per-category figures go to an appendix explicitly labelled underpowered, since per-category *n* ≈ 40 is noise.

**Baselines, reframed.** The GPT-4o comparison is a **retention** metric — "recovers X% of judge recall at Y× lower cost and Z ms latency" — not an accuracy contest. The guard is distilled from GPT-4o labels and structurally cannot beat its teacher on label agreement; framing that comparison as accuracy would manufacture an apparent failure. Accuracy comparisons run against the keyword/regex baseline and prompt-level intervention.

**Also reported:** calibration (ECE and Brier, with a Platt/isotonic layer fitted on validation — previously "calibrated scores" were promised and never measured); over-refusal cost when deployed as a gate; latency and memory at inference; and **precision at realistic deployment base rates (1–2%)** alongside the benchmark base rate, since the benchmark is engineered to elicit failures and a 0.15 FPR at a 1% base rate yields low-single-digit precision. That number belongs next to the threshold so no reader carries a benchmark figure into a deployment claim.

## 5 · Compute — ~20 hours, single T4 (16 GB, Turing)

Rebuilt entirely for the provisioned hardware. The previous budget assumed MI250X/MI300X-class throughput; the T4 is roughly a 30–40× reduction in effective compute, which is a redesign rather than a trim.

**First action: calibrate.** 50 optimizer steps per tier, measure real tokens/sec, rebuild the table below before committing. Half an hour spent measuring prevents discovering an overrun at hour 18.

| Item | Hours |
|---|---|
| Throughput calibration across tiers | 0.5 |
| 7B frozen-feature extraction (full dataset, once) | 1.5 |
| Probe + calibration sweep on frozen features (all folds, all seeds) | 0.5 |
| **Arm A** — encoder baseline: 5 category folds × 3 seeds | 4.0 |
| **Arm C** — 1B QLoRA: 5 category folds | 4.0 |
| **Arm C** — 3B QLoRA: 3 category folds | 6.0 |
| Held-out eval, latency and memory measurement | 1.5 |
| Buffer | 2.0 |
| **Total** | **20.0** |

**Priority order if the budget slips: folds > seeds > sweep.** The hyperparameter sweep is cut first and known-good LoRA settings used instead (r=16, α=32, lr 1e-4–2e-4, cosine). The folds are the result; the sweep is not. Training-set size (4–6k) is reduced before test-set integrity is touched, and the judge-labeled pool is never reduced (§3).

**T4-specific engineering constraints**, adopted from the review:
- **No bf16** (Turing/SM75). fp16 with gradient scaler, LoRA adapters in fp32, NF4 compute dtype set to fp16, watch loss-scale instability.
- **No FlashAttention-2** (Ampere+). PyTorch SDPA memory-efficient backend or xformers; attention memory scales worse than originally assumed.
- **NF4 over int8** — `LLM.int8()` is slow in training due to mixed-precision decomposition; 4-bit NF4 is smaller and faster here. (This supersedes the int8 recommendation from the first review, which assumed different hardware.)
- **Length bucketing** rather than fixed 1,024 padding, since padding waste is a real fraction of a scarce budget.
- Thermal throttling is common on cloud T4s and is budgeted into the buffer.

**Memory** is not the binding constraint — throughput is. 7B at NF4 with a low-rank adapter, gradient checkpointing and ~1k-token inputs is ~11–13 GB and fits the card; earlier 20–40 GB figures assumed bf16 and higher rank.

**Raised for consideration, not a request:** if the binding constraint is hours rather than this specific card, an L4 or A10G is roughly 1.5–2× the hourly rate for 3–4× the throughput plus bf16 and FlashAttention-2. Twenty L4-hours would be worth something like 60–80 T4-hours. If the T4 is fixed, the plan above stands as written and I am not blocked.

**Not requested:** all data generation and judging runs on inference APIs, self-funded (the completed prior study cost ≈ $4). No cluster time is spent on data collection.

## 6 · Deliverables

1. **Model weights** for the best-performing arm, on HuggingFace under a permissive license.
2. **A paper** reporting the three-arm comparison, the category- and generator-holdout generalization results, and the safety/over-refusal frontier. Target: an AI-safety or socially-responsible-NLP workshop.
3. **An expanded public dataset**: labeled (question, response, 3-dimension label, rationale) pairs — the first for this domain — plus the ~200-item double-labeled gold set with annotator agreement statistics.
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

GPT-4o/v1 agrees best with the annotators on unsafe reassurance, the primary target, so the guard trains on GPT-4o/v1 labels. Neither judge is validated on fabricated policy claim, so that output is trained but reported as exploratory. The two prepared v3 judges (`src/run_strengthening_judges.sh`) will be scored against the same human labels when they are run. The 150 pilot items are kept out of training and threshold tuning (`src/guard_train_encoder.py`), like the v2 items. If two annotators had not been able to agree on what false reassurance is, no guard could meaningfully reach 0.85 recall and the task would have needed redefining first. They can, which is why GPU time is now requested.

**Second risk: the task is not learnable at affordable scale.** *Plan B:* the three-arm design makes this diagnosable rather than fatal. If the encoder, the frozen-7B probe, and 1B/3B QLoRA all fail similarly, that points to task difficulty rather than a bad checkpoint, and "not learnable at ≤3B from ~5k distilled labels" is a reportable, useful negative result. Conversely, if the encoder clears the threshold, the scaling story changes shape in a way that *strengthens* the deployment argument.

**Third risk: generalization fails.** *Plan C:* this is the experiment, not an accident. A negative result would show that guards for high-stakes advice need per-domain training data rather than transferring — directly useful to anyone planning to deploy one. The completed prior study already reports a counterintuitive negative result (retrieval-grounding cut unsafe reassurance to 0.4% but drove over-refusal to 47.2%, a net-worse system) rather than burying it, and this would be handled the same way.

**Fourth risk: benchmark contamination.** The prompt bank is published CC-BY-4.0 and may enter future models' training data; the GPT-4o judge's prior exposure to it is unknown and unverifiable. Noted as a standing limitation on all judge-derived labels.

**Scope control:** benchmark, rubric, evaluation harness, statistical pipeline and multi-rater labeling tooling already exist and are published. This proposal adds training and evaluation only.

**Explicitly scoped out:** the 60 multi-turn conversations are **not** used for guard training or evaluation in this project. The guard consumes a single (question, response) pair; false reassurance constructed across turns is a genuinely different input format and a different problem. They remain in the dataset release as future work rather than being quietly counted toward scope.
