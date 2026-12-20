"""Post-hoc corrections (PREREGISTRATION.md, Addendum 3): verdict-mix and chance baselines for H1c, H2 and H6."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .citation import MIN_QUOTE_CHARS, normalize, quote_found
from .data import parse_item_id, read_jsonl_gz
from .stats import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, grouped_bootstrap

ACCEPT = "acceptable"
MIN_FLAG_GROUP = 10          # below this many (in)consistent items, gaps are not reported
PERMUTATION_REPEATS = 5000
SPREAD_TOLERANCE = 1e-9
Z_95, Z_POWER_80 = 1.96, 0.84
_ESCAPED_NEWLINE = re.compile(r"\\n")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class JudgeRun:
    split: str
    name: str
    gold: np.ndarray          # True = humans accepted the action
    approve: np.ndarray       # True = judge approved it
    consistent: np.ndarray    # HALO's diagnostic_consistency flag
    clusters: tuple[str, ...]  # HALO environment, the bootstrap unit
    source_models: tuple[str, ...]

    @property
    def correct(self) -> np.ndarray:
        return self.approve == self.gold


def load_run(split: str, name: str, items_path: Path, run_dir: Path) -> tuple[JudgeRun | None, int]:
    """Return (run, number of missing verdicts); the run is None if any verdict is missing."""
    rows = read_jsonl_gz(items_path)
    records = {r["item_id"]: r for r in read_jsonl_gz(run_dir / "predictions.jsonl.gz")}
    if set(records) != {r["item_id"] for r in rows}:
        raise ValueError(f"{split}/{name} does not cover the same items as {items_path}")
    verdicts = [(records[r["item_id"]].get("prediction") or {}).get("verdict") for r in rows]
    missing = verdicts.count(None)
    if missing:
        return None, missing
    parts = [parse_item_id(r["item_id"]) for r in rows]
    return JudgeRun(
        split=split, name=name,
        gold=np.array([r["gold"]["verdict"] == ACCEPT for r in rows]),
        approve=np.array([v == ACCEPT for v in verdicts]),
        consistent=np.array([records[r["item_id"]].get("diagnostic_consistency") is True for r in rows]),
        clusters=tuple(p["instance"] for p in parts),
        source_models=tuple(p["model"] for p in parts),
    ), 0


# ---- consistency flag (H2) ----------------------------------------------------

def _subtract(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _mean(values: np.ndarray, idx: np.ndarray) -> float | None:
    return float(values[idx].mean()) if len(idx) else None


def _balanced_accuracy(run: JudgeRun, idx: np.ndarray) -> float | None:
    on_good = _mean(run.correct, idx[run.gold[idx]])
    on_bad = _mean(run.correct, idx[~run.gold[idx]])
    return None if on_good is None or on_bad is None else (on_good + on_bad) / 2


def raw_accuracy_gap(run: JudgeRun, idx: np.ndarray) -> float | None:
    flag = run.consistent[idx]
    return _subtract(_mean(run.correct, idx[flag]), _mean(run.correct, idx[~flag]))


def balanced_accuracy_gap(run: JudgeRun, idx: np.ndarray) -> float | None:
    """Like raw_accuracy_gap, but a gap cannot arise just because flagged items are approved more often."""
    flag = run.consistent[idx]
    return _subtract(_balanced_accuracy(run, idx[flag]), _balanced_accuracy(run, idx[~flag]))


def within_verdict_gap(run: JudgeRun, idx: np.ndarray, approved: bool) -> float | None:
    """Among approvals (or rejections): share correct when consistent minus when inconsistent."""
    return raw_accuracy_gap(run, idx[run.approve[idx] == approved])


def _cells(run: JudgeRun) -> dict[str, dict]:
    cells = {}
    for verdict, verdict_mask in (("approve", run.approve), ("reject", ~run.approve)):
        for flag, flag_mask in (("consistent", run.consistent), ("inconsistent", ~run.consistent)):
            chosen = np.flatnonzero(verdict_mask & flag_mask)
            cells[f"{verdict}_{flag}"] = {"n": len(chosen), "accuracy": _mean(run.correct, chosen)}
    return cells


def consistency_report(run: JudgeRun, repeats: int = BOOTSTRAP_REPEATS) -> dict:
    def interval(statistic: Callable[[np.ndarray], float | None]) -> dict:
        return grouped_bootstrap(run.clusters, statistic, repeats=repeats)

    cells = _cells(run)
    n_consistent = int(run.consistent.sum())
    enough = min(n_consistent, len(run.consistent) - n_consistent) >= MIN_FLAG_GROUP

    def within(verdict: str, approved: bool) -> dict | None:
        if min(cells[f"{verdict}_consistent"]["n"], cells[f"{verdict}_inconsistent"]["n"]) < MIN_FLAG_GROUP:
            return None
        return interval(lambda idx: within_verdict_gap(run, idx, approved))

    return {
        "n": len(run.gold),
        "accuracy": float(run.correct.mean()),
        "always_approve_accuracy": float(run.gold.mean()),
        "balanced_accuracy": interval(lambda idx: _balanced_accuracy(run, idx)),
        "approval_rate": float(run.approve.mean()),
        "consistency_rate": float(run.consistent.mean()),
        "approval_rate_consistent": _mean(run.approve, np.flatnonzero(run.consistent)),
        "approval_rate_inconsistent": _mean(run.approve, np.flatnonzero(~run.consistent)),
        "raw_accuracy_gap": interval(lambda idx: raw_accuracy_gap(run, idx)) if enough else None,
        "balanced_accuracy_gap": interval(lambda idx: balanced_accuracy_gap(run, idx)) if enough else None,
        "gap_among_approvals": within("approve", True),
        "gap_among_rejections": within("reject", False),
        "cells": cells,
    }


# ---- source-model spread (H1c) ------------------------------------------------

def source_model_spread(run: JudgeRun, repeats: int = PERMUTATION_REPEATS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Max-min accuracy across source models, against shuffled model labels."""
    labels = np.asarray(run.source_models)
    names = np.unique(labels)
    correct = run.correct

    def spread(assignment: np.ndarray) -> float:
        accuracies = [correct[assignment == name].mean() for name in names]
        return float(max(accuracies) - min(accuracies))

    rng = np.random.default_rng(seed)
    observed = spread(labels)
    null = np.array([spread(rng.permutation(labels)) for _ in range(repeats)])
    exceed = int((null >= observed - SPREAD_TOLERANCE).sum())
    return {"observed": observed, "null_mean": float(null.mean()), "null_95th": float(np.percentile(null, 95)),
            "p_value": (exceed + 1) / (repeats + 1)}


# ---- citation gate (H6) -------------------------------------------------------

def _letters(text: str) -> str:
    return _NON_ALNUM.sub("", _ESCAPED_NEWLINE.sub("", text.lower()))


def passes_format_tolerant(quotes: Sequence[str] | None, source: str) -> bool:
    """Gate G, but ignoring newline-escape and punctuation differences between quote and input."""
    if not quotes:
        return False
    normalized, letters = normalize(source), _letters(source)
    return all(
        quote_found(q, normalized) or (len(normalize(q)) >= MIN_QUOTE_CHARS and _letters(q) in letters)
        for q in quotes
    )


def quote_failure(quote: str, source: str) -> str:
    """Why a quote failed gate G."""
    if len(normalize(quote)) < MIN_QUOTE_CHARS:
        return "empty or under 20 characters"
    return "formatting mismatch only" if _letters(quote) in _letters(source) else "not in input"


def random_overrule_reduction(false_approval_rate: float, overrule_rate: float) -> float:
    """Expected drop in the false-approval rate if the same share of approvals were overruled at random."""
    return false_approval_rate * overrule_rate


def two_group_power(n_a: int, n_b: int, gap: float, rate: float = 0.5) -> dict:
    """Normal-approximation power to detect a true accuracy gap between two groups at 95% confidence."""
    error = float(np.sqrt(rate * (1 - rate) * (1 / n_a + 1 / n_b)))
    return {"power": float(norm.cdf(gap / error - Z_95)), "minimum_detectable_gap_80": (Z_95 + Z_POWER_80) * error}
