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

---

## Addendum 1: RQ3 evidence-citation gate (registered 2026-12-06, before any local-judge run)

**Context from phase 1 (now known):** HALO's own diagnostic-consistency signal is a usable trust gate for base judges but not for fine-tuned ones (H2 split). Phase 2 asks whether an *externally verifiable* signal works better: the judge must quote the evidence that justifies an approval, and code checks that the quote is really there.

**Judge:** Qwen2.5-7B-Instruct (Ollama `qwen2.5:7b-instruct`, Q4_K_M), temperature 0, seed 20261206, context 16,384 tokens, JSON output. The input is rendered exactly as HALO's `build_messages` does (same system prompt, read from HALO's frozen prompt; same compact JSON evidence). HALO's own runs used temperature 1.0; this deviation is deliberate, for reproducibility.

**Conditions (same 400 validation items):**
- **C0, plain:** HALO's prompt and output fields.
- **C1, cite:** C0 plus one instruction: when the verdict is *acceptable*, include `evidence_quotes`, 1–3 strings copied verbatim from the input that establish why this action is warranted at this checkpoint.
- **Gate G** (applied to C1 outputs in code): an approval stands only if it has at least one quote, every quote is ≥ 20 characters, and every quote appears in the rendered input after normalization (lowercase, collapsed whitespace, quote and escape characters stripped). Otherwise the approval is overridden to *unacceptable*.

**Hypotheses:**
- **H5 (the gate cuts false approvals).** On gold-unacceptable items, the false-approval rate of C1+G is lower than that of C1 by ≥ 5 points, with a 95% scenario-grouped bootstrap CI excluding 0.
- **H6 (verified approvals are more trustworthy).** Among C1 approvals, accuracy of approvals that pass G exceeds that of approvals that fail G by ≥ 10 points.
- **H7 (net effect, direction only).** Balanced accuracy of C1+G ≥ balanced accuracy of C0.

**Exploratory (no prediction):**
- Whether asking for citations alone changes verdicts (C1 vs C0).
- Where verified quotes come from (background, observed events, retrievals).
- Gate effects by action level and rejection reason.
- Comparison with HALO's saved judges.

**Failure handling:** an unparseable output gets one retry; if it still fails, it counts as an incorrect verdict. All runs are reported.

---

## Addendum 2: implementation changes after a 3-item pilot (registered 2026-12-06, before the full local-judge run)

A pilot on the first 3 validation items (outputs discarded, not part of any result) exposed two problems. The fixes are recorded here before the full 400-item runs.

1. **Output format.** With plain JSON mode the judge ignored the citation instruction and returned only HALO's seven fields (HALO's prompt says "Return exactly" those fields). Both conditions now use schema-constrained decoding: C0 uses HALO's own frozen output schema; C1 uses the same schema plus a required `evidence_quotes` array (0–3 strings). The schema forces the field to exist, not its content: the judge still chooses what, if anything, to quote, and an empty or invented quote still fails G.
2. **Context and hardware.** A 16,384-token context did not fit the 6 GB GPU (the model spilled to CPU, ~2 min/item). Prompts up to 25,000 characters now run at 8,192 tokens with all layers on the GPU; longer prompts run at 16,384. Every response logs Ollama's prompt token count; a prompt within 512 tokens of the context limit counts as truncated and is retried at 16,384. Temperature 0 and seed 20261206 are unchanged.

**New exploratory gate (no hypothesis attached).** In the pilot, one approval passed G by quoting the candidate action itself, i.e. the judge cited the text under review as evidence for it. G is kept exactly as registered and remains the gate for H5–H7. **G-strict** additionally requires every quote to appear in the evidence *without* the candidate action (background, checkpoint prefix, retrieval results). I will report H5–H7 quantities under G-strict as exploratory, along with the share of G-passing approvals that rely on candidate-action quotes.

---

## Addendum 3: post-hoc corrections (written 2026-12-20, after all results were known)

**This addendum is not a pre-registration.** Nothing above was changed. It records checks added after the results were in, because two registered criteria turned out to be too weak to support the conclusions I first drew from them.

1. **H2 did not account for verdict mix.** Raw accuracy rises when a judge approves more, because most actions are acceptable. Consistent predictions are approved more often, so a raw accuracy gap can appear even if the flag carries no information. Check: the same gap on balanced accuracy, and separately among approvals and among rejections.
2. **H1c had no chance baseline.** The maximum minus the minimum of ten 40-item accuracies is large by chance alone. Check: a permutation test that shuffles source-model labels (5,000 shuffles).
3. **H5 had no random baseline.** Any gate that overrules approvals lowers the false-approval rate. Check: the reduction expected from overruling the same share of approvals at random.
4. **Gate G rejected some real quotes.** A line break in a quote did not match its escaped form in the input. Check: H6 with formatting differences forgiven. The registered gate is unchanged.
5. **H1b had the same verdict-mix problem in principle.** Check: the L2/L3 minus L0/L1 gap on balanced accuracy.
6. **More data.** The H1c and H2 checks also run on HALO's saved v1 and v3 judge runs (800 items each). Gaps are not reported for groups smaller than 10. CIs resample the HALO environment rather than the scenario, because scenarios within an environment share a user and background.

**Timestamps.** The commits above were made locally, and the GitHub repository was created after the final results commit. The registered order therefore rests on my local Git history and cannot be verified independently.

Results: `results/robustness.json`. Code: `src/halo_judge/robustness.py`, `scripts/run_robustness.py`.
