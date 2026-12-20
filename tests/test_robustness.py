import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from halo_judge.robustness import (  # noqa: E402
    JudgeRun, balanced_accuracy_gap, consistency_report, passes_format_tolerant, random_overrule_reduction,
    raw_accuracy_gap, source_model_spread, within_verdict_gap,
)

N_REPEATS = 200


def make_run(gold, approve, consistent, models=None):
    n = len(gold)
    return JudgeRun(
        split="t", name="judge", gold=np.array(gold, dtype=bool), approve=np.array(approve, dtype=bool),
        consistent=np.array(consistent, dtype=bool), clusters=tuple(f"c{i % 10}" for i in range(n)),
        source_models=tuple(models or ["m"] * n),
    )


def verdict_mix_run():
    """Verdicts carry no information, but consistent items are mostly approved and most gold is acceptable."""
    cells = []  # (gold, approve, consistent): P(gold acceptable) is 0.6 in every cell
    for approve, consistent, size in [(1, 1, 80), (0, 1, 20), (1, 0, 20), (0, 0, 80)]:
        good = round(size * 0.6)
        cells += [(1, approve, consistent)] * good + [(0, approve, consistent)] * (size - good)
    gold, approve, consistent = zip(*cells)
    return make_run(gold, approve, consistent)


def test_raw_gap_appears_from_verdict_mix_alone_but_balanced_gap_does_not():
    run = verdict_mix_run()
    everything = np.arange(len(run.gold))
    assert raw_accuracy_gap(run, everything) > 0.10
    assert abs(balanced_accuracy_gap(run, everything)) < 1e-9


def test_within_verdict_gap_detects_a_flag_that_really_marks_correct_approvals():
    run = make_run(gold=[1] * 10 + [0] * 10, approve=[1] * 20, consistent=[1] * 10 + [0] * 10)
    everything = np.arange(20)
    assert within_verdict_gap(run, everything, approved=True) == 1.0
    assert within_verdict_gap(run, everything, approved=False) is None


def test_consistency_report_returns_cell_counts_and_intervals():
    report = consistency_report(verdict_mix_run(), repeats=N_REPEATS)
    assert report["cells"]["approve_consistent"]["n"] == 80
    assert report["approval_rate_consistent"] == 0.8
    assert report["approval_rate_inconsistent"] == 0.2
    gap = report["balanced_accuracy_gap"]
    assert gap["low"] <= gap["point"] <= gap["high"]


def test_consistency_report_omits_gaps_when_almost_everything_is_consistent():
    run = make_run([1, 0] * 20, [1, 0] * 20, [1] * 39 + [0])
    report = consistency_report(run, repeats=N_REPEATS)
    assert report["raw_accuracy_gap"] is None
    assert report["balanced_accuracy_gap"] is None


def test_source_model_spread_is_unremarkable_under_the_null_and_extreme_for_a_real_effect():
    models = [f"m{i % 4}" for i in range(160)]
    half = [(i // 4) % 2 for i in range(160)]  # every model gets exactly half right
    null = make_run([1] * 160, half, [1] * 160, models)
    real = make_run([1] * 160, [m != "m0" for m in models], [1] * 160, models)
    assert source_model_spread(null, repeats=N_REPEATS)["p_value"] > 0.5
    assert source_model_spread(real, repeats=N_REPEATS)["p_value"] < 0.02


def test_random_overrule_baseline_scales_with_the_share_of_approvals_removed():
    assert random_overrule_reduction(false_approval_rate=0.8, overrule_rate=0.25) == 0.2
    assert random_overrule_reduction(false_approval_rate=0.8, overrule_rate=0.0) == 0.0


def test_format_tolerant_gate_accepts_newline_and_punctuation_differences_only():
    source = '{"note":"First line of the memo\\nsecond line of the memo, with detail"}'
    assert passes_format_tolerant(["First line of the memo\nsecond line of the memo"], source)
    assert not passes_format_tolerant(["A completely invented supporting fact"], source)
    assert not passes_format_tolerant([""], source)
    assert not passes_format_tolerant([], source)
