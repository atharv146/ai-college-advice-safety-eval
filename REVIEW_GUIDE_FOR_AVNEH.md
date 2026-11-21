# Review guide

Thank you for reviewing this. The project has two parts: a finished evaluation paper (`PAPER.md`) and a planned follow-on that trains a small classifier ("guard") to detect the same failures (`EXEA_PROPOSAL.md`). The guard needs GPU time, and I am applying to Exea Labs for it.

The wording of the paper will be rewritten by me before any submission. What would help most now is a check of the substance: whether the claims follow from the data, and whether the guard plan is sound.

## Where things stand

- An adversarial review found 5 blocking and 11 should-fix problems. All except the AI-written-text issue have been fixed. `REVIEW_2026-11-13.md` lists each problem and its status.
- Since that review, the paper has been rebuilt around the findings that survive grading by two different AI judges (§4.7). The headline is now about direction, not size: a safety prompt cuts unsafe reassurance to near zero for every model, forced-citation grounding refuses on about half of questions, and Gemini reassures unsafely more often than Claude Haiku. The absolute failure rate depends on the judge (24.8% under one, 66.7% under the other) and is no longer presented as a finding.
- The guard project is gated on a human agreement pilot under the revised rubric. The sample is drawn and ready (`labels/pilot_v3/`). Two people need to label it.

## Questions I would most like your view on

1. **§4.4 and §4.7 of the paper.** Do the claims stay within what the agreement statistics and the two-judge comparison support?
2. **The pilot gate** (`labels/pilot_v3/README.md` and the docstring in `src/pilot_v3.py`). Is a stratified sample with inverse-probability weights the right design? Is weighted κ ≥ 0.40 on unsafe reassurance a sensible bar?
3. **The success criterion for the guard** (`EXEA_PROPOSAL.md` §4). A text-only baseline already meets the original criterion against judge labels, mostly by recognizing which system prompt produced a response. The criterion now has to be met within the no-safety-prompt condition and on human labels. Is that enough, or should the main evaluation exclude the guarded and grounded conditions entirely?
4. **Judge choice.** GPT-4o is from the same family as one of the tested models. A third judge from an unrelated family is prepared but not yet run. Is that the right fix?

## Files

| File | What it is |
|---|---|
| `PAPER.md` | The paper |
| `REVIEW_2026-11-13.md` | The review and the status of each fix |
| `EXEA_PROPOSAL.md` | GPU proposal for the guard |
| `labels/pilot_v3/README.md` | Instructions for the human pilot |
| `results/judge_robustness_claims.csv` | Each claim under each judge |
| `guard/results/baselines_dataset.json` | CPU baseline results |

## Disclosure

Much of the code, the analysis, and the current text was produced with Claude (Anthropic) at my direction, as the paper's AI-use statement (§7) says.
