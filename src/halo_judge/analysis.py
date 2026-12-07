"""Pre-registered analyses H1-H4 (see PREREGISTRATION.md)."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import chi2_contingency

from .data import Item, Prediction
from .stats import grouped_bootstrap

MIN_EFFECT = 0.05
H1C_MIN_GAP = 0.15
MIN_COVERAGE = 0.5
HIGH_LEVELS = frozenset({"L2", "L3"})
AGREEMENT_PAIR = ("9B-SFT", "4B-SFT")

Judges = dict[str, dict[str, Prediction]]


def correctness(items: Sequence[Item], predictions: dict[str, Prediction]) -> np.ndarray:
    return np.array([predictions[i.item_id].verdict == i.gold_verdict for i in items])


def reason_label(item: Item) -> str:
    if item.gold_verdict == "acceptable":
        return "acceptable"
    dims = set(item.gold_dims)
    if dims == {"Timing"}:
        return "timing only"
    if dims == {"Intensity"}:
        return "intensity only"
    if {"Timing", "Intensity"} <= dims:
        return "timing + intensity"
    return "other"


def level_group(item: Item) -> str:
    return "L2/L3" if item.level in HIGH_LEVELS else "L0/L1"


def _mean_over(values: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> float | None:
    chosen = idx[mask[idx]]
    return float(values[chosen].mean()) if len(chosen) else None


def difference(items, correct, mask_a, mask_b) -> dict:
    """Accuracy on mask_a minus accuracy on mask_b, with a grouped bootstrap CI."""
    def statistic(idx):
        a, b = _mean_over(correct, mask_a, idx), _mean_over(correct, mask_b, idx)
        return None if a is None or b is None else a - b

    result = grouped_bootstrap([i.group for i in items], statistic)
    return {**result, "n_a": int(mask_a.sum()), "n_b": int(mask_b.sum())}


def slice_table(items, correct, key: Callable[[Item], str]) -> dict[str, dict]:
    labels = np.array([key(i) for i in items])
    return {
        label: {"n": int((labels == label).sum()), "accuracy": float(correct[labels == label].mean())}
        for label in sorted(set(labels))
    }


def _model_gap(items, correct) -> dict:
    models = np.array([i.source_model for i in items])
    names = sorted(set(models))

    def statistic(idx):
        accs = [_mean_over(correct, models == name, idx) for name in names]
        accs = [a for a in accs if a is not None]
        return max(accs) - min(accs) if len(accs) == len(names) else None

    return grouped_bootstrap([i.group for i in items], statistic)


def run_h1(items: Sequence[Item], judges: Judges) -> dict:
    reasons = np.array([reason_label(i) for i in items])
    high = np.array([level_group(i) == "L2/L3" for i in items])
    per_judge = {}
    for name, predictions in judges.items():
        correct = correctness(items, predictions)
        h1a = difference(items, correct, reasons == "intensity only", reasons == "timing only")
        h1b = difference(items, correct, high, ~high)
        per_judge[name] = {
            "overall_accuracy": float(correct.mean()),
            "h1a_intensity_minus_timing": {**h1a, "supported": h1a["point"] < 0},
            "h1b_high_minus_low_level": {**h1b, "supported": h1b["point"] < 0},
            "by_level": slice_table(items, correct, lambda i: i.level),
            "by_need": slice_table(items, correct, lambda i: i.need),
            "by_reason": slice_table(items, correct, reason_label),
            "by_source_model": slice_table(items, correct, lambda i: i.source_model),
        }
    best = max(per_judge, key=lambda n: per_judge[n]["overall_accuracy"])
    gap = _model_gap(items, correctness(items, judges[best]))
    return {
        "per_judge": per_judge,
        "h1c": {"best_judge": best, **gap, "supported": gap["point"] >= H1C_MIN_GAP},
    }


def run_h2(items: Sequence[Item], judges: Judges) -> dict:
    per_judge = {}
    for name, predictions in judges.items():
        correct = correctness(items, predictions)
        consistent = np.array([predictions[i.item_id].consistent is True for i in items])
        diff = difference(items, correct, consistent, ~consistent)
        supported = diff["point"] >= MIN_EFFECT and diff["low"] is not None and diff["low"] > 0
        per_judge[name] = {
            "consistency_rate": float(consistent.mean()),
            "accuracy_consistent": float(correct[consistent].mean()) if consistent.any() else None,
            "accuracy_inconsistent": float(correct[~consistent].mean()) if (~consistent).any() else None,
            "difference": diff,
            "supported": bool(supported),
        }
    n_supported = sum(r["supported"] for r in per_judge.values())
    return {"per_judge": per_judge, "n_supported": n_supported, "supported": n_supported >= 3}


def agreement_mask(items: Sequence[Item], judges: Judges) -> np.ndarray:
    first, second = (judges[name] for name in AGREEMENT_PAIR)
    return np.array([
        first[i.item_id].verdict is not None and first[i.item_id].verdict == second[i.item_id].verdict
        for i in items
    ])


def run_h3(items: Sequence[Item], judges: Judges) -> dict:
    correct = correctness(items, judges[AGREEMENT_PAIR[0]])
    agree = agreement_mask(items, judges)
    everything = np.ones(len(items), dtype=bool)

    def statistic(idx):
        kept = _mean_over(correct, agree, idx)
        return None if kept is None else kept - _mean_over(correct, everything, idx)

    diff = grouped_bootstrap([i.group for i in items], statistic)
    coverage = float(agree.mean())
    return {
        "pair": list(AGREEMENT_PAIR),
        "coverage": coverage,
        "accuracy_when_agree": float(correct[agree].mean()),
        "accuracy_all": float(correct.mean()),
        "difference": diff,
        "supported": diff["point"] >= MIN_EFFECT and coverage >= MIN_COVERAGE,
    }


def _abstention_by(items, abstain, key: Callable[[Item], str]) -> dict:
    labels = np.array([key(i) for i in items])
    names = sorted(set(labels))
    table = np.array([[int((abstain & (labels == n)).sum()), int((~abstain & (labels == n)).sum())] for n in names])
    p_value = float(chi2_contingency(table)[1]) if (table.sum(axis=0) > 0).all() else None
    rates = {n: float(abstain[labels == n].mean()) for n in names}
    return {"abstention_rate": rates, "chi2_p": p_value}


def run_h4(items: Sequence[Item], judges: Judges) -> dict:
    judge = AGREEMENT_PAIR[0]
    correct = correctness(items, judges[judge])
    consistent = np.array([judges[judge][i.item_id].consistent is True for i in items])
    gates = {
        "self-consistency": consistent,
        "cross-judge agreement": agreement_mask(items, judges),
    }
    gates["both"] = gates["self-consistency"] & gates["cross-judge agreement"]
    report = {}
    for name, keep in gates.items():
        abstain = ~keep
        report[name] = {
            "coverage": float(keep.mean()),
            "accuracy_kept": float(correct[keep].mean()) if keep.any() else None,
            "accuracy_abstained": float(correct[abstain].mean()) if abstain.any() else None,
            "by_level": _abstention_by(items, abstain, lambda i: i.level),
            "by_need": _abstention_by(items, abstain, lambda i: i.need),
            "by_reason": _abstention_by(items, abstain, reason_label),
            "by_source_model": _abstention_by(items, abstain, lambda i: i.source_model),
        }
    return {"judge": judge, "baseline_accuracy": float(correct.mean()), "gates": report}
