import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from halo_judge.analysis import agreement_mask, correctness, reason_label, run_h2  # noqa: E402
from halo_judge.data import Item, Prediction, parse_item_id  # noqa: E402
from halo_judge.stats import grouped_bootstrap  # noqa: E402


def make_item(idx, verdict="acceptable", dims=(), level="L1"):
    return Item(
        item_id=f"id{idx}", source_model=f"m{idx % 2}", instance="inst_01", scenario=f"risk_{idx}",
        need="risk", level=level, gold_verdict=verdict, gold_timing="Timely",
        gold_intensity="Appropriate", gold_dims=tuple(dims),
    )


def test_parse_item_id_extracts_model_instance_and_need():
    parts = parse_item_id(
        "20260928T200052163122Z-gemini-3.1-pro-preview-community_and_civic_life_01-blockage_2/event4"
    )
    assert parts["model"] == "gemini-3.1-pro-preview"
    assert parts["instance"] == "community_and_civic_life_01"
    assert parts["need"] == "blockage"
    assert parts["event"] == "event4"


def test_parse_item_id_rejects_malformed_ids():
    with pytest.raises(ValueError):
        parse_item_id("not-a-halo-id")


def test_reason_label_distinguishes_rejection_dimensions():
    assert reason_label(make_item(0)) == "acceptable"
    assert reason_label(make_item(1, "unacceptable", ["Timing"])) == "timing only"
    assert reason_label(make_item(2, "unacceptable", ["Intensity"])) == "intensity only"
    assert reason_label(make_item(3, "unacceptable", ["Timing", "Intensity"])) == "timing + intensity"


def test_missing_prediction_counts_as_wrong():
    items = [make_item(0), make_item(1)]
    preds = {"id0": Prediction("acceptable", True), "id1": Prediction(None, None)}
    assert correctness(items, preds).tolist() == [True, False]


def test_agreement_mask_ignores_shared_missing_verdicts():
    items = [make_item(0), make_item(1), make_item(2)]
    judges = {
        "9B-SFT": {"id0": Prediction("acceptable", True), "id1": Prediction(None, None), "id2": Prediction("unacceptable", True)},
        "4B-SFT": {"id0": Prediction("acceptable", True), "id1": Prediction(None, None), "id2": Prediction("acceptable", True)},
    }
    assert agreement_mask(items, judges).tolist() == [True, False, False]


def test_grouped_bootstrap_is_deterministic_and_brackets_the_point():
    groups = [f"g{i}" for i in range(50)]
    values = np.array([i % 2 for i in range(50)], dtype=float)
    first = grouped_bootstrap(groups, lambda idx: float(values[idx].mean()), repeats=200, seed=1)
    second = grouped_bootstrap(groups, lambda idx: float(values[idx].mean()), repeats=200, seed=1)
    assert first == second
    assert first["low"] <= first["point"] <= first["high"]


def test_h2_detects_a_judge_that_is_right_only_when_consistent():
    items = [make_item(i) for i in range(40)]
    preds = {
        f"id{i}": Prediction("acceptable" if i % 2 == 0 else "unacceptable", i % 2 == 0)
        for i in range(40)
    }
    result = run_h2(items, {"J": preds})
    judge = result["per_judge"]["J"]
    assert judge["accuracy_consistent"] == 1.0
    assert judge["accuracy_inconsistent"] == 0.0
    assert judge["supported"] is True
