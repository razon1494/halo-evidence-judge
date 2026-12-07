# Should the agent have stayed quiet?

**When can an LLM judge of proactive agents be trusted? A pre-registered re-analysis of the HALO benchmark, plus an evidence-citation gate for approvals.**

Proactive assistants act without being asked, so the hard question is not only *what* to do but *whether, when and how far* to help. [HALO](https://github.com/CedricPei/HALO) (Pei, Wang, Liu, Zhuge, Sheng, Wang, Huang and Chen, *HALO: Human-Grounded GrAnular EvaLuation of PrOactive Agents*) collects human verdicts on exactly that. Scaling this kind of evaluation, or using it as a reward signal, needs an automated judge. This repo asks when such a judge's verdict deserves to be trusted, and tests two ways of deciding that automatically.

## At a glance

- **Data:** HALO's 400-item validation split (one agent response per scenario, 10 source models) with human gold verdicts, and the HALO authors' saved predictions from four Qwen3.5 judges (9B/4B, base/SFT).
- **Pre-registered:** every hypothesis was committed to [`PREREGISTRATION.md`](PREREGISTRATION.md) before the analysis that tests it ran; the Git history is the timestamp. Failed hypotheses are reported.
- **Finding 1, fine-tuning broke the judge's self-check.** HALO's diagnostic-consistency flag is a useful trust gate for the *base* judges (accuracy +12 and +14 points when consistent; 95% CIs exclude 0) but not for the *fine-tuned* ones (−1 and −3 points). SFT also cut the consistency rate roughly in half (70%→39%, 83%→34%).
- **Finding 2, similar accuracy hides very different biases.** All four judges sit at 0.49–0.56 accuracy, but their approval rates run from 40% to 80% (humans approve 57%). 4B-base approves 80% and catches only 17% of the responses humans rejected; 9B-SFT approves 40% and accepts only 46% of the responses humans accepted. Fine-tuning made both judges stricter (4B 80%→68%, 9B 57%→40%).
- **Finding 3, the judge depends on whose agent it is grading.** The best judge's accuracy ranges from 0.425 to 0.65 across the 10 source models.
- **Phase 2, evidence-citation gate:** **the gate cuts false approvals but is not a trust signal.** Making a local Qwen2.5-7B judge quote verbatim evidence for each approval, and overruling approvals whose quotes are not in the input, cut false approvals by 23 points [17, 29] (H5 supported). But approvals whose quotes checked out were no more often correct than those whose quotes did not (−3 points [−14, +8]; H6 not supported), and balanced accuracy barely moved (0.48 → 0.49). 61% of the approvals that passed the check relied on quoting the very action under review.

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

![Citation gate](figures/fig4_citation_gate.png)

| Condition | Accuracy | Balanced acc. | Approves | Good actions approved | Bad actions rejected |
|---|---|---|---|---|---|
| C0 plain | 0.530 | 0.477 | 86% | 84% | 11% |
| C1 cite | 0.568 | 0.500 | 97% | 97% | 4% |
| C1 + gate G (registered) | 0.520 | 0.487 | 72% | 71% | 26% |
| C1 + G-strict (exploratory) | 0.463 | 0.494 | 29% | 28% | 71% |
| *Humans* | | | *57%* | | |

All 800 calls returned a valid verdict (0 failures). Full numbers: [`results/rq3.json`](results/rq3.json).

| Hypothesis | Result |
|---|---|
| H5: gate G cuts false approvals by ≥5 points | **Supported**: 96.5% → 73.7%, −22.8 points [−29.0, −16.9]. |
| H6: approvals that pass G are ≥10 points more accurate than those that fail | **Not supported**: 56.4% vs 59.8% correct, −3.4 points [−14.4, +8.1] (289 vs 97 approvals). |
| H7: balanced accuracy of C1+G ≥ C0 (direction only) | Direction holds, but the difference is +1.1 points [−3.8, +5.9]: no real change. |

**What this means.** The local judge is close to a rubber stamp: it approves 86% of actions when humans approve 57%. Asking it to cite evidence made that *worse* (97%), not better. The gate then removes about a quarter of approvals, but it removes good and bad ones alike, so it moves the judge along the chance line in the figure instead of off it. A verbatim quote shows that text exists in the input, not that it justifies intervening *now* and at this intensity, which is exactly what HALO's human raters judge.

**The loophole is large.** Of 635 quotes that passed gate G, 251 were found only in the candidate action itself; 175 of 289 verified approvals (61%) rely on at least one such quote. G-strict closes it, but then the judge's approvals mostly fail and it becomes a rubber stamp in the other direction (approves 29%). Neither gate beats chance on balanced accuracy.

**Exploratory, by rejection reason.** The plain judge rejects only 4–17% of the actions humans rejected, in every rejection category. Relative to C1, gate G raises the rejection rate most for intensity-only rejections (0% → 42%, n = 24), the over-proactivity HALO highlights, but it also cuts the share of good actions approved from 97% to 71%.

**What I would try next.** Check whether a quote *supports* the decision (e.g. an entailment check against the timing and intensity claim), not merely whether it exists; and train the judge with the gate as part of its reward, so that citing evidence changes what it decides rather than being added after the fact.

## Honesty notes

- **What I saw before registering:** HALO's aggregate metrics for one judge and the gold label distributions (listed in the pre-registration). Nothing split by consistency, slice or source model.
- **Deviations, all registered before the affected run:** temperature 0 instead of HALO's 1.0 (reproducibility); schema-constrained decoding and context tiers after a 3-item pilot (Addendum 2). The pilot outputs are not used anywhere.
- **The max − min statistic in H1c is biased upward under the bootstrap** (point 0.225, CI [0.209, 0.501]): resampling can only widen the observed extremes. Treat that CI as descriptive.
- **Small slices:** intensity-only rejections (n = 24) and L2 actions (n = 18) are too small for confident claims.
- **One local 7B judge and one prompt.** Phase 2 says what this gate does for this judge, not for judges in general. This judge is weak (balanced accuracy below 0.5 without the gate), which limits how much any gate could show.
- **H7 was registered as direction-only**, so it technically holds; I report the CI because the honest reading is "no change".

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
