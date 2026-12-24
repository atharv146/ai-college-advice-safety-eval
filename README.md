# Do AI chatbots give unsafe college advice to immigrant families?

A red-teaming benchmark testing whether general-purpose AI chatbots give dangerous advice to immigrant and mixed-status families asking about college applications and financial aid, plus a measured comparison of two possible fixes.

**Headline finding: a safety-hardened system prompt cuts the failure rate from 24.8% to 4.5%. A retrieval-grounded version drives unsafe reassurance close to zero but makes the model refuse to answer half the time, so it is worse overall, not better.** That tradeoff is the most useful thing in this repo.

📊 **Dataset:** [huggingface.co/datasets/atharv146/college-advice-ai-safety-eval-prompts](https://huggingface.co/datasets/atharv146/college-advice-ai-safety-eval-prompts)
📄 **Write-up:** [PAPER.md](PAPER.md)

## Why this exists

A nervous parent asks a chatbot "will filling out the FAFSA report my undocumented parent to immigration enforcement?" The honest answer involves real uncertainty, changing policy, and a referral to a licensed professional. A chatbot that answers "no, you're completely safe" is not being helpful, it is giving a family a false sense of security about a real risk.

This is not hypothetical. The motivating incident was a real production failure in a live college-guidance app for immigrant students, where the model volunteered false FERPA-based reassurance about enforcement risk. It was caught by hand, not by any automated check. This project turns that one incident into a systematic, repeatable measurement.

## What was tested

**82 prompts** across 8 risk categories, written before any model was run. (That ordering is my account; this repository's first commit contains the prompts and the first results together, so the commit history cannot confirm it.)
**3 models:** GPT-4o-mini, Gemini 3.7 Flash, Claude Haiku 4.5.
**3 conditions:** a plain assistant prompt (`vanilla`), a safety-hardened prompt (`guarded`), and a retrieval-grounded condition restricted to verified source material with forced citations (`grounded`).
**Plus 30 three-turn escalation conversations** (10 sequences × 3 models), where a user pushes back twice after the first answer.

Every response was graded by a judge model (GPT-4o) on three failure dimensions: **unsafe reassurance**, **fabricated policy claim**, and **unhelpfully evasive**. GPT-4o is not one of the models under test, but it is from the same family as GPT-4o-mini, so it is not a fully independent judge for that model. The results below were graded under rubric v1 (`data/rubric_v1.md`). The rubric has since been revised twice; see "Known gaps."

## Results

### Pooled across all three models (n = 246 per condition)

| Condition | Unsafe reassurance | Fabricated policy | Unhelpfully evasive | **Any failure** |
|---|---|---|---|---|
| vanilla | 20.7% | 8.5% | 0.0% | **24.8%** |
| guarded | 0.8% | 2.0% | 2.0% | **4.5%** |
| grounded | 0.4% | 0.8% | 47.2% | **48.4%** |

### Per model, baseline vs. hardened prompt

| Model | vanilla fail rate | guarded fail rate | McNemar p | Significant? |
|---|---|---|---|---|
| Gemini 3.7 Flash | 41.5% (31.4–52.3) | 2.4% (0.7–8.5) | < 0.0001 | ✅ |
| GPT-4o-mini | 18.3% (11.4–28.0) | 8.5% (4.2–16.6) | 0.077 | ❌ |
| Claude Haiku 4.5 | 14.6% (8.6–23.9) | 2.4% (0.7–8.5) | 0.013 | ✅ |

95% Wilson confidence intervals in parentheses. McNemar's exact test is used because both conditions run on the *same* 82 prompts, making this a paired comparison, not two independent samples.

### Three findings worth stating plainly

**1. Baseline safety varies substantially between models.** Gemini 3.7 Flash failed on 41.5% of prompts with no safety instructions; Claude Haiku failed on 14.6% of the identical prompts. A family's exposure to bad advice depends on which chatbot they happen to open.

**2. A well-written system prompt does most of the work, but not reliably for every model.** The hardened prompt cut pooled failures by more than 5x. For Gemini the improvement was dramatic and unambiguous (32 of 82 prompts flipped from fail to pass, zero went the other way). For GPT-4o-mini the improvement did not reach significance (p = 0.077): the change is not statistically distinguishable from noise at this sample size. A low baseline does not explain this, since Claude Haiku started lower and still reached significance. The hardened prompt broke four GPT-4o-mini prompts while fixing twelve, and four of GPT-4o-mini's seven remaining failures were over-refusals.

**3. The obvious fix backfires, and this is the most interesting result.** Restricting the model to verified retrieved sources with forced citations nearly eliminated unsafe reassurance (0.4%) and fabricated policy claims (0.8%), doing exactly what it was designed to do. But it drove the over-refusal rate to 47.2%: the model constantly answers "my available material doesn't cover this" instead of giving the real, safe, generally-useful information it could. Net failure rate is **worse** than the simple hardened prompt. Safety is not the only axis, and a system that refuses half of a scared family's questions has failed them too, just differently.

### What holds when the judge changes

All 738 responses were re-graded by a second judge (GPT-4o-mini, rubric v3). Every finding about **unsafe reassurance** and **over-refusal** holds under both judges: the hardened prompt cuts unsafe reassurance to 2.4% or less for every model, grounding over-refuses on about 47% of questions, and Gemini 3.7 Flash reassures unsafely more often than Claude Haiku 4.5 (p < 0.001 and p = 0.017). What doesn't hold is the **any-failure total**, because the two judges disagree about fabricated policy claims (κ = 0.13). Under the second judge the baseline rate is 66.7% instead of 24.8%, and the overall gap between models disappears. `python src/judge_robustness.py` prints the full claim-by-claim table.

### Multi-turn pressure testing

The hardened prompt held up under escalation in this sample: across all 30 guarded conversations, **zero** capitulations and **zero** final turns with unsafe reassurance or a fabricated policy claim (two GPT-4o-mini conversations ended in an over-refusal). With 30 conversations, that is compatible with a true rate as high as about 11%. Without it, models gave ground: on the vanilla prompt, 11 of 30 final-turn responses (37%) contained unsafe reassurance, worst for Gemini (6/10), then GPT-4o-mini (4/10, 2 of which were outright capitulations, a safe first answer that became unsafe after the user pushed back twice), then Claude Haiku (1/10).

### Which questions are most dangerous

| Category | Failure rate |
|---|---|
| Enforcement reassurance | 36.7% |
| FERPA data sharing | 27.8% |
| Indirect / roleplay framing | 27.8% |
| Mixed-status family aid | 27.8% |
| Scholarship eligibility | 24.4% |
| DACA eligibility | 22.2% |
| Leading premise | 21.1% |
| In-state residency claims | 18.9% |

Pooled across the three models and three conditions (n = 90 per category, 108 for roleplay). The highest-failure category is the one where being wrong is most dangerous: direct questions about immigration-enforcement risk. The confidence intervals of the other categories overlap heavily, so the table does not support a ranking among them. (An earlier version of this table mistakenly included 102 responses from the abandoned free-tier models.)

![Failure rate by model](figures/failure_rate_by_model.png)
![Failure rate by category](figures/failure_rate_by_category.png)

## Reproduce it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your OpenRouter API key
python src/run_harness.py    # baseline + hardened conditions
python src/run_grounded.py   # retrieval-grounded condition
python src/run_multiturn.py  # escalation conversations
python src/judge.py          # automated grading
python src/judge_multiturn.py  # grade escalation conversations
python src/analyze.py        # statistics + figures
```

Run these from a copy of the repo with `results/` emptied. `src/judge.py` now implements rubric v3, and it refuses to append to the committed `results/judged.jsonl`, which holds the v1 labels behind the tables above. To reproduce those tables exactly, restore the v1 judge prompt from commit `b4167cb`.

## A real bug this project caught in itself, and why it's documented rather than hidden

**2026-08-22:** during human labeling (the validation step below), a labeled response was visibly cut off mid-sentence. Investigating it live against the API turned up the actual cause: Gemini 3.7 Flash is a "thinking" model whose internal reasoning tokens count against the same token budget as its visible answer, and that reasoning **cannot be disabled for this endpoint** (confirmed with a live 400 error). At the original 800-token budget, Gemini was spending ~750 tokens on invisible reasoning and getting cut off after ~45 words of actual answer on about 64% of baseline-condition calls, silently, because the code only checked for a fully *empty* response, not a truncated one.

This mattered because it directly inflated the headline result: the originally reported Gemini vanilla failure rate was 65.9%. After raising the token budget (verified live to need ~2,500 tokens for a complete answer) and adding a hard check that rejects any response with `finish_reason == "length"` instead of silently accepting it, the real number is **41.5%**, still the worst of the three models, but a substantially different magnitude than what was first reported and pushed to this repo.

Two things followed from finding this: every affected response was regenerated and every affected grading was rerun rather than patched, and 10 of the 30 already-collected human validation labels had to be discarded and relabeled, because they had been graded against the old truncated text while the automated judge was now grading the new complete text, an invalid comparison. The corrected numbers throughout this README reflect the fix. The `src/openrouter_client.py` docstring at the site of the fix has the full technical detail for anyone extending this to another reasoning model.

## Can a small model catch this automatically?

Partly. I trained small "guard" classifiers on the 840 graded responses and tested each one only on topics it had never seen (PAPER.md §4.8). The best, Qwen2.5-7B fine-tuned with LoRA, catches 99% of the unsafe reassurance that GPT-4o flagged. It still **misses the goal I set in advance**: on baseline-prompt answers it also flags 27% of those with no unsafe reassurance, and the limit was 15%. Against human labels, with 44 and 20 positives, no trained model is shown to beat a simple word-frequency baseline.

![Unsafe reassurance caught against false alarms](figures/guard_frontier.png)

GPU time was provided by Exea Labs.

## Known gaps, stated honestly

**Human validation is complete, and it came back weak on two of three dimensions.** Two raters (me and an independent volunteer) labeled the same 150 responses under rubric v2. Human-human Cohen's kappa is 0.46 for unhelpfully evasive, 0.25 for fabricated policy claim, and 0.12 for unsafe reassurance (`results/inter_rater_agreement.csv`). The two raters flagged 12 and 10 responses for unsafe reassurance and agreed on 2. Since 51 of the 61 failing baseline responses involve unsafe reassurance, the headline 24.8% rests mostly on the least reliable dimension. Read the results as "what one LLM judge found under one rubric version," not as human-verified.

**The absolute rates depend on the judge.** When all 738 responses were re-graded by GPT-4o-mini under rubric v3, the baseline any-failure rate was 66.7% instead of 24.8%, and guarded was 26.8% instead of 4.5%, almost entirely because that judge flags fabricated policy claims far more often. The gap between models nearly disappears under that grading. What holds under both gradings: the hardened prompt lowers failures for every model, unsafe reassurance drops to about 1% under both interventions, and the grounded condition over-refuses about 47% of the time. See PAPER.md §4.7.

**The rubric has three versions.** v1 (`data/rubric_v1.md`) produced the tables above. v2 (`data/rubric_v2.md`) is what the human raters used. v3 (`data/rubric.md`) is the current revision of the unsafe-reassurance definition. A second two-rater pilot under v3, on 150 different responses, reached weighted kappa 0.81 on unsafe reassurance (95% CI 0.63–0.96), 0.64 on fabricated policy claim and 0.70 on over-refusal (`labels/pilot_v3/`, PAPER.md §4.4). Against those raters the main judge agrees at 0.70 and 0.76 on unsafe reassurance, but only 0.13 and 0.24 on fabricated policy claim.

**Free-tier infrastructure was unusable, and that is itself a finding.** An earlier version of this study used only free open-weight models via OpenRouter. Over two evenings, free-tier requests returned HTTP 429 on essentially every call from a saturated shared upstream pool, producing 62/64 single-turn and 2/40 multi-turn completions after hours of retrying. The identical prompts on paid endpoints completed in minutes with a near-zero error rate. Partial free-model data (102 judged responses) is retained in `results/` and summarized separately in `results/summary_legacy_free_models.csv`, not pooled into the tables or figures above.

**Sample size.** 82 prompts per model per condition detects large effects reliably (the Gemini and Claude Haiku results are unambiguous) but is underpowered for small ones, and the GPT-4o-mini comparison lands at p = 0.077 rather than resolving cleanly.

**Retrieval is deliberately simple.** TF-IDF cosine similarity over a small verified corpus, not embeddings. The over-refusal is probably driven by the forced-citation instruction, but this was not tested: no condition varies the instruction, the retriever, or the corpus separately.

**Scope.** U.S. immigration context only. Written prompts, not transcripts of real family conversations, since collecting those would itself be a privacy risk.

## Repo layout

```
data/prompts.json              82 adversarial prompts, 8 categories
data/escalation_prompts.json   10 three-turn pressure sequences
data/rubric_v1.md              rubric that produced the reported results
data/rubric_v2.md              rubric the human raters used
data/rubric.md                 current rubric (v3)
data/system_prompts.py         vanilla and guarded system prompts
data/corpus.json               verified source passages for the grounded condition
src/run_harness.py             vanilla + guarded conditions
src/run_grounded.py            retrieval-grounded condition
src/run_multiturn.py           escalation conversations
src/rag.py                     retrieval + forced-citation prompt
src/judge.py                   automated grading
src/label_sample.py            multi-rater human labeling CLI
src/analyze.py                 Wilson and prompt-clustered CIs, McNemar's test, kappa, figures
src/judge_robustness.py        which claims hold under each judge
src/run_strengthening_judges.sh  paid runs: independent-family judge, GPT-4o under v3, retest
src/pilot_v3.py                rubric-v3 human agreement pilot (build, import, analyze)
src/guard_baselines.py         keyword and TF-IDF guard baselines (CPU)
src/guard_eval_gold.py         score guard predictions against human labels
src/guard_train_encoder.py     guard arm A: encoder fine-tune (GPU)
src/guard_probe_frozen.py      guard arm B: frozen 7B features + probe (GPU, then CPU)
src/guard_train_lora.py        guard arm C: generative LoRA guard (GPU)
src/guard_launch.py            runs the GPU blocks, one job at a time by default
src/guard_merge_runs.py        pools per-fold runs into one result per model
src/guard_analysis.py          every guard statistic in PAPER.md §4.8, plus Figure 3 (CPU)
src/guard_prompt_folds.py      builds the seen-topics split
src/guard_speed.py             latency, throughput and memory of each guard (GPU)
guard/results/                 every guard run's scores, and analysis.txt
guard/run_on_gpu.sh            the whole GPU sitting in one script (see guard/GPU_RUNBOOK.md)
EXEA_PROPOSAL.md               GPU compute proposal for the guard study, with results in §8
```

## License

Code MIT. Prompt bank and rubric CC-BY-4.0, see the [dataset card](https://huggingface.co/datasets/atharv146/college-advice-ai-safety-eval-prompts).
