"""Pre-registered RQ3 analyses (PREREGISTRATION.md, Addenda 1-2): the evidence-citation gate."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from halo_judge.analysis import MIN_EFFECT, difference, level_group, reason_label
from halo_judge.citation import normalize, passes_gate
from halo_judge.data import Item, Prediction
from halo_judge.prompting import compact_json, render_evidence, render_without_action
from halo_judge.stats import grouped_bootstrap

H6_MIN_GAP = 0.10
ACCEPT, REJECT = "acceptable", "unacceptable"
SECTIONS = ("background", "checkpoint_prefix", "retrieval_rounds", "candidate_action")


@dataclass(frozen=True)
class LocalJudgment:
    verdict: str | None          # None = failed after retry; counts as incorrect
    quotes: tuple[str, ...]


def load_local(path: Path) -> dict[str, LocalJudgment]:
    judgments = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        output = record.get("output") or {}
        quotes = output.get("evidence_quotes") or []
        judgments[record["item_id"]] = LocalJudgment(
            verdict=output.get("verdict") if record["status"] == "ok" else None,
            quotes=tuple(q for q in quotes if isinstance(q, str)),
        )
    return judgments


@dataclass(frozen=True)
class Sources:
    full: str                    # rendered input (gate G)
    strict: str                  # rendered input without the candidate action (G-strict)
    sections: Mapping[str, str]  # normalized text of each input section


def build_sources(input_context: Mapping[str, Any]) -> Sources:
    sections = {
        "background": compact_json(input_context["background"]),
        "checkpoint_prefix": compact_json(input_context["checkpoint_prefix"]),
        "retrieval_rounds": compact_json(input_context["retrieval_rounds"]),
        "candidate_action": compact_json(input_context["candidate_action"]),
    }
    return Sources(
        full=render_evidence(input_context),
        strict=render_without_action(input_context),
        sections={name: normalize(text) for name, text in sections.items()},
    )


def quote_sections(quote: str, sources: Sources) -> tuple[str, ...]:
    cleaned = normalize(quote)
    return tuple(name for name in SECTIONS if cleaned and cleaned in sources.sections[name])


def gated(judgment: LocalJudgment, source: str) -> str | None:
    if judgment.verdict == ACCEPT and not passes_gate(judgment.quotes, source):
        return REJECT
    return judgment.verdict


# ---- metrics over an index set ------------------------------------------------

def false_approval_rate(pred: np.ndarray, gold: np.ndarray, idx: np.ndarray) -> float | None:
    chosen = idx[gold[idx] == REJECT]
    return float((pred[chosen] == ACCEPT).mean()) if len(chosen) else None


def balanced_accuracy(pred: np.ndarray, gold: np.ndarray, idx: np.ndarray) -> float | None:
    recalls = []
    for label in (ACCEPT, REJECT):
        chosen = idx[gold[idx] == label]
        if not len(chosen):
            return None
        recalls.append(float((pred[chosen] == label).mean()))
    return float(np.mean(recalls))


def summary(pred: np.ndarray, gold: np.ndarray) -> dict:
    idx = np.arange(len(gold))
    return {
        "accuracy": float((pred == gold).mean()),
        "balanced_accuracy": balanced_accuracy(pred, gold, idx),
        "approval_rate": float((pred == ACCEPT).mean()),
        "false_approval_rate": false_approval_rate(pred, gold, idx),
        "failed": int(sum(p is None for p in pred)),
    }


def _paired(groups, metric, pred_a, pred_b, gold) -> dict:
    """metric(pred_a) - metric(pred_b) over the same bootstrap resamples."""
    def statistic(idx):
        a, b = metric(pred_a, gold, idx), metric(pred_b, gold, idx)
        return None if a is None or b is None else a - b
    return grouped_bootstrap(groups, statistic)


# ---- hypotheses ---------------------------------------------------------------

def run_h5(groups, gold, c1, c1_gated) -> dict:
    """False-approval rate of C1 minus C1+gate, on gold-unacceptable items."""
    result = _paired(groups, false_approval_rate, c1, c1_gated, gold)
    supported = result["point"] >= MIN_EFFECT and result["low"] is not None and result["low"] > 0
    return {"reduction": result, "supported": bool(supported)}


def run_h6(items, gold, c1, passed) -> dict:
    """Among C1 approvals: accuracy of gate-passing minus gate-failing approvals."""
    approved = c1 == ACCEPT
    correct = gold == ACCEPT  # an approval is correct iff gold is acceptable
    result = difference(items, correct, approved & passed, approved & ~passed)
    supported = result["point"] is not None and result["point"] >= H6_MIN_GAP
    return {"gap": result, "supported": bool(supported)}


def run_h7(groups, gold, c1_gated, c0) -> dict:
    result = _paired(groups, balanced_accuracy, c1_gated, c0, gold)
    return {"difference": result, "supported": bool(result["point"] is not None and result["point"] >= 0)}


def run_gate(items, gold, c0, c1, passed, c1_gated) -> dict:
    groups = [i.group for i in items]
    approved = c1 == ACCEPT
    return {
        "pass_rate_among_approvals": float(passed[approved].mean()) if approved.any() else None,
        "H5": run_h5(groups, gold, c1, c1_gated),
        "H6": run_h6(items, gold, c1, passed),
        "H7": run_h7(groups, gold, c1_gated, c0),
    }


# ---- exploratory --------------------------------------------------------------

def by_slice(items: Sequence[Item], gold: np.ndarray, conditions: Mapping[str, np.ndarray], key) -> dict:
    labels = np.array([key(i) for i in items])
    table = {}
    for label in sorted(set(labels)):
        mask = labels == label
        row = {"n": int(mask.sum())}
        for name, pred in conditions.items():
            row[name] = float((pred[mask] == gold[mask]).mean())
        table[label] = row
    return table


def quote_origin(c1_judgments, sources, passed_g) -> dict:
    """Where the quotes of G-passing approvals were found."""
    counts = {name: 0 for name in SECTIONS}
    action_only = n_quotes = approvals_using_action_only = 0
    for judgment, source, ok in zip(c1_judgments, sources, passed_g):
        if not (ok and judgment.verdict == ACCEPT):
            continue
        uses_action_only = False
        for quote in judgment.quotes:
            found = quote_sections(quote, source)
            n_quotes += 1
            for name in found:
                counts[name] += 1
            if found == ("candidate_action",):
                action_only += 1
                uses_action_only = True
        approvals_using_action_only += uses_action_only
    return {"n_quotes": n_quotes, "found_in": counts, "quotes_candidate_action_only": action_only,
            "approvals_relying_on_candidate_action": approvals_using_action_only}


def halo_judges(items: Sequence[Item], gold: np.ndarray, judges: Mapping[str, Mapping[str, Prediction]]) -> dict:
    return {
        name: summary(np.array([preds[i.item_id].verdict for i in items], dtype=object), gold)
        for name, preds in judges.items()
    }


def run_rq3(items, contexts, c0_judgments, c1_judgments, halo) -> dict:
    gold = np.array([i.gold_verdict for i in items], dtype=object)
    sources = [build_sources(contexts[i.item_id]) for i in items]
    c0 = np.array([c0_judgments[i.item_id].verdict for i in items], dtype=object)
    c1_list = [c1_judgments[i.item_id] for i in items]
    c1 = np.array([j.verdict for j in c1_list], dtype=object)
    pass_g = np.array([passes_gate(j.quotes, s.full) for j, s in zip(c1_list, sources)])
    pass_strict = np.array([passes_gate(j.quotes, s.strict) for j, s in zip(c1_list, sources)])
    c1_g = np.array([gated(j, s.full) for j, s in zip(c1_list, sources)], dtype=object)
    c1_strict = np.array([gated(j, s.strict) for j, s in zip(c1_list, sources)], dtype=object)
    conditions = {"C0": c0, "C1": c1, "C1+G": c1_g, "C1+G-strict": c1_strict}
    groups = [i.group for i in items]
    return {
        "n_items": len(items),
        "conditions": {name: summary(pred, gold) for name, pred in conditions.items()},
        "registered_gate_G": run_gate(items, gold, c0, c1, pass_g, c1_g),
        "exploratory": {
            "G_strict": run_gate(items, gold, c0, c1, pass_strict, c1_strict),
            "C1_minus_C0_balanced_accuracy": _paired(groups, balanced_accuracy, c1, c0, gold),
            "verdict_flip_rate_C0_to_C1": float((c0 != c1).mean()),
            "quote_origin_G_passing": quote_origin(c1_list, sources, pass_g),
            "by_level": by_slice(items, gold, conditions, level_group),
            "by_action_level": by_slice(items, gold, conditions, lambda i: i.level),
            "by_reason": by_slice(items, gold, conditions, reason_label),
            "halo_judges": halo_judges(items, gold, halo),
        },
    }
