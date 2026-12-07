# Should the agent have stayed quiet?

**When can an LLM judge of proactive agents be trusted? A pre-registered re-analysis of the HALO benchmark, plus an evidence-citation gate for approvals.**

Proactive assistants act without being asked, so the hard question is not only *what* to do but *whether, when and how far* to help. [HALO](https://github.com/CedricPei/HALO) (*Human-Grounded Granular Evaluation of Proactive Agents*) collects human verdicts on exactly that. Scaling this kind of evaluation, or using it as a reward signal, needs an automated judge. This repo asks when such a judge's verdict deserves to be trusted, and tests two ways of deciding that automatically.

## At a glance

- **Data:** HALO's 400-item validation split (one agent response per scenario, 10 source models) with human gold verdicts, and the HALO authors' saved predictions from four Qwen3.5 judges (9B/4B, base/SFT).
- **Pre-registered:** every hypothesis was committed to [`PREREGISTRATION.md`](PREREGISTRATION.md) before the analysis that tests it ran; the Git history is the timestamp. Failed hypotheses are reported.
- **Finding 1, fine-tuning broke the judge's self-check.** HALO's diagnostic-consistency flag is a useful trust gate for the *base* judges (accuracy +12 and +14 points when consistent; 95% CIs exclude 0) but not for the *fine-tuned* ones (−1 and −3 points). SFT also cut the consistency rate roughly in half (70%→39%, 83%→34%).
- **Finding 2, similar accuracy hides very different biases.** All four judges sit at 0.49–0.56 accuracy, but their approval rates run from 40% to 80% (humans approve 57%). 4B-base approves 80% and catches only 17% of the responses humans rejected; 9B-SFT approves 40% and accepts only 46% of the responses humans accepted. Fine-tuning made both judges stricter (4B 80%→68%, 9B 57%→40%).
- **Finding 3, the judge depends on whose agent it is grading.** The best judge's accuracy ranges from 0.425 to 0.65 across the 10 source models.
- **Phase 2, evidence-citation gate:** <!-- RQ3-HEADLINE -->

## Why this matters

If a judge is used as a reward or filter (e.g. training on failure-taxonomy feedback), you need to know *which* of its verdicts to believe. A single accuracy number cannot tell you that. Two cheap signals look promising: the judge's own consistency, and whether it can point to the evidence behind an approval. Phase 1 tests the first on existing judges; phase 2 tests the second on a local judge.

## Phase 1: re-analysis of HALO's saved judges (H1–H4)

![Consistency gate](figures/fig1_consistency_gate.png)

![Leniency](figures/fig2_leniency.png)

![Source models](figures/fig3_source_models.png)

| Hypothesis | Result |
|---|---|
| H1a: intensity-only rejections are judged worse than timing-only ones | Directional for 3/4 judges, but CIs include 0 (only 24 vs 53 items). **Not supported.** |
| H1b: high-intensity actions (L2/L3) are judged worse | **Falsified**: 9B-base is 17.8 points *better* on L2/L3 [6.3, 29.8]. |
| H1c: the best judge's accuracy varies ≥15 points across source models | **Supported** (22.5 points). |
| H2: diagnostic consistency gates accuracy for ≥3/4 judges | **Split**: yes for both base judges, no for both SFT judges (2/4). |
| H3: SFT-judge agreement raises accuracy ≥5 points at ≥50% coverage | Coverage 54%, +3.9 points [−0.5, 8.7]. **Not supported.** |
| H4 (exploratory): who gets abstained on | The consistency gate abstains unevenly by rejection reason (χ² p = 0.006) and source model (p = 0.010); the agreement gate abstains on 71% of intensity-only rejections. |

Full numbers: [`results/analysis.json`](results/analysis.json).

## Phase 2: an evidence-citation gate (H5–H7)

A local judge (Qwen2.5-7B-Instruct, temperature 0) sees HALO's exact prompt and evidence. In condition **C1** it must also return `evidence_quotes` for any approval. **Gate G** keeps an approval only if every quote (≥20 characters) appears verbatim in the input; otherwise the approval becomes a rejection. **C0** is the plain HALO prompt.

<!-- RQ3-RESULTS -->

## Honesty notes

- **What I saw before registering:** HALO's aggregate metrics for one judge and the gold label distributions (listed in the pre-registration). Nothing split by consistency, slice or source model.
- **Deviations, all registered before the affected run:** temperature 0 instead of HALO's 1.0 (reproducibility); schema-constrained decoding and context tiers after a 3-item pilot (Addendum 2). The pilot outputs are not used anywhere.
- **The max − min statistic in H1c is biased upward under the bootstrap** (point 0.225, CI [0.209, 0.501]): resampling can only widen the observed extremes. Treat that CI as descriptive.
- **Small slices:** intensity-only rejections (n = 24) and L2 actions (n = 18) are too small for confident claims.
- **One local 7B judge and one prompt.** Phase 2 says what this gate does for this judge, not for judges in general.

## Reproduce

```bash
git clone https://github.com/CedricPei/HALO ../HALO        # data and saved judge runs (not redistributed here)
pip install -r requirements.txt
python -m pytest -q
python scripts/run_analysis.py --halo-dir ../HALO          # phase 1 -> results/analysis.json
ollama pull qwen2.5:7b-instruct
python scripts/run_local_judge.py --halo-dir ../HALO --condition plain
python scripts/run_local_judge.py --halo-dir ../HALO --condition cite
python scripts/run_rq3.py --halo-dir ../HALO               # phase 2 -> results/rq3.json
python scripts/make_figures.py
```

Phase 2 ran on one RTX 4050 laptop GPU (6 GB), about 8 s per item.

## Layout

```
PREREGISTRATION.md      hypotheses H1-H7 and addenda, committed before each analysis
src/halo_judge/         data loading, stats (grouped bootstrap), analyses, prompting, citation gate
scripts/                analysis, local-judge runner, figures
results/                analysis.json (phase 1), rq3.json (phase 2)
figures/                figures used here
tests/                  unit tests (pytest)
```

## Data and license

Code: MIT. HALO's data and model outputs are **not** included. HALO's repository had no license file when this was written, so this repo only reads a local clone. Raw local-judge outputs, which quote HALO inputs, stay out of the repo. All benchmark design and human annotation credit belongs to the HALO authors.

Author: Arifur Rahman ([ari-fur.com](https://ari-fur.com)).
