# Pre-registration: When should an LLM judge of proactive agents be trusted?

Registered: 2026-12-06, before any of the analyses below were run. The Git commit that adds this file is the timestamp.

## Data

- HALO (github.com/CedricPei/HALO), `outputs/judge_bench_v4/validation.jsonl.gz`: 400 agent responses (40 from each of 10 source models), one per scenario, each with a human gold label: verdict (acceptable/unacceptable), timing (Timely/Premature/Belated/Inaction), intensity (Appropriate/Excessive/Insufficient/null), action level (L0–L3), and rejection dimensions.
- Saved predictions from four judges on the same 400 items, made by the HALO authors: Qwen3.5-9B base, Qwen3.5-9B SFT, Qwen3.5-4B base, Qwen3.5-4B SFT (`judge_bench_v4*/runs/*/predictions.jsonl.gz`). Each prediction carries a `diagnostic_consistency` flag computed by HALO's own checker.

## What I had already seen before registering (disclosed)

- Aggregate `metrics.json` for the 9B SFT judge only: verdict accuracy 0.56, Cohen's κ 0.145; diagnostics consistent on 39.25% of items; predicted "acceptable" rate 39.75% vs. 57.25% gold.
- The gold label distributions above.

I had **not** seen any accuracy split by consistency, slice or source model, or any cross-judge agreement.

## Hypotheses

**H1 (aggregate hides where judges fail).**
- H1a: For each judge, verdict accuracy on gold-unacceptable items rejected *only* for Intensity is lower than on items rejected *only* for Timing.
- H1b: For each judge, verdict accuracy is lower on high-intensity actions (L2/L3, prepare and execute) than on L0/L1.
- H1c: For the best judge by overall accuracy, verdict accuracy differs across the 10 source models by at least 15 points (max − min).

**H2 (self-consistency gate, the EviSQL idea).** A judge's verdict is more trustworthy when its own diagnostics support it. For at least 3 of 4 judges, accuracy on diagnostically consistent predictions exceeds accuracy on inconsistent ones by ≥ 5 points, with a 95% scenario-grouped bootstrap CI that excludes 0.

**H3 (cross-judge agreement gate).** When the 9B SFT and 4B SFT judges agree on the verdict, accuracy on those items is ≥ 5 points higher than the 9B SFT judge's accuracy on all 400 items, with coverage ≥ 50%.

**H4 (exploratory; no direction predicted).**
- Compare the coverage–accuracy trade-off of the two gates.
- Test whether abstention falls unevenly, i.e. whether items a gate refuses to judge are concentrated in particular action levels, need types or source models. This is the "cost of silence" EviSQL reported.

## Analysis plan

- Metric: verdict accuracy vs. human gold, plus Cohen's κ where reported.
- CIs: scenario-grouped bootstrap, 2,000 resamples, seed 20261206.
- Paired comparisons use the same bootstrap resamples.
- All four judges are reported, including any where a hypothesis fails. A failed hypothesis is a result, not something to drop.

## Later phases (to be pre-registered in an addendum before they run)

- RQ3: an evidence-citation gate, in which a local judge must cite the retrieved evidence that warrants an intervention before approving it.
- RQ4: robustness of judge verdicts to meaning-preserving tone rewrites of the agent response.
