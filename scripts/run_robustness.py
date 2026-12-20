"""Run the post-hoc corrections (PREREGISTRATION.md, Addendum 3) and write results/robustness.json."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from halo_judge.analysis import level_group  # noqa: E402
from halo_judge.citation import normalize, passes_gate, quote_found  # noqa: E402
from halo_judge.data import VALIDATION_PATH, load_all, load_items, parse_item_id, read_jsonl_gz  # noqa: E402
from halo_judge.prompting import render_evidence  # noqa: E402
from halo_judge.robustness import (  # noqa: E402
    ACCEPT, consistency_report, load_run, passes_format_tolerant, quote_failure, random_overrule_reduction,
    source_model_spread, two_group_power,
)
from halo_judge.rq3 import H6_MIN_GAP, balanced_accuracy, load_local  # noqa: E402
from halo_judge.stats import grouped_bootstrap  # noqa: E402

OUTPUTS = Path("outputs")
V4_TRAIN = OUTPUTS / "judge_bench_v4/train.jsonl.gz"
SPLITS = {"v1": OUTPUTS / "judge_bench_v1/test.jsonl.gz", "v3": OUTPUTS / "judge_bench_v3/test.jsonl.gz",
          "v4": VALIDATION_PATH}
RUNS = {  # every saved run with one prediction per item
    ("v4", "9B-base"): "judge_bench_v4/runs/qwen3.5-9b-base",
    ("v4", "4B-base"): "judge_bench_v4_qwen35_4b/runs/qwen3.5-4b-base",
    ("v4", "9B-SFT"): "judge_bench_v4/runs/qwen3.5-9b-sft",
    ("v4", "4B-SFT"): "judge_bench_v4_qwen35_4b/runs/qwen3.5-4b-sft",
    ("v3", "9B-base"): "judge_bench_v3/runs/qwen3.5-9b-base",
    ("v3", "9B-SFT"): "judge_bench_v3/runs/qwen3.5-9b-sft",
    ("v3", "GPT-6-sol 4-shot"): "judge_bench_v3/runs/gpt-6-sol-4shot-default",
    ("v1", "9B-base (first pass)"): "judge_bench_v1/runs/qwen3.5-9b",
    ("v1", "9B-base"): "judge_bench_v1/runs/qwen3.5-9b-retried",
    ("v1", "9B-SFT (thinking)"): "judge_bench_v1/runs/qwen3.5-9b-sft",
    ("v1", "9B-SFT"): "judge_bench_v1/runs/qwen3.5-9b-sft-nothink",
}


def scenario(item_id: str) -> str:
    parts = parse_item_id(item_id)
    return f"{parts['instance']}/{parts['scenario']}"


def judge_reports(halo_dir: Path) -> dict:
    reports, excluded = {}, {}
    for (split, name), run_dir in RUNS.items():
        run, missing = load_run(split, name, halo_dir / SPLITS[split], halo_dir / OUTPUTS / run_dir)
        key = f"{split}/{name}"
        if run is None:
            excluded[key] = {"missing_verdicts": missing}
            continue
        reports[key] = {"consistency": consistency_report(run), "source_model_spread": source_model_spread(run)}
    return {"runs": reports, "excluded_runs": excluded}


def scenario_overlap(halo_dir: Path) -> dict:
    train = {scenario(r["item_id"]) for r in read_jsonl_gz(halo_dir / V4_TRAIN)}
    validation = {scenario(r["item_id"]) for r in read_jsonl_gz(halo_dir / VALIDATION_PATH)}
    return {"v4_validation_scenarios": len(validation), "also_in_v4_training": len(validation & train)}


def action_level_gaps(halo_dir: Path) -> dict:
    """H1b with verdict mix removed: balanced accuracy on L2/L3 minus L0/L1 actions."""
    items, judges = load_all(halo_dir)
    gold = np.array([i.gold_verdict for i in items], dtype=object)
    high = np.array([level_group(i) == "L2/L3" for i in items])
    clusters = [i.instance for i in items]

    def gap(predictions) -> dict:
        verdicts = np.array([predictions[i.item_id].verdict for i in items], dtype=object)

        def statistic(idx):
            on_high = balanced_accuracy(verdicts, gold, idx[high[idx]])
            on_low = balanced_accuracy(verdicts, gold, idx[~high[idx]])
            return None if on_high is None or on_low is None else on_high - on_low
        return grouped_bootstrap(clusters, statistic)

    return {name: gap(predictions) for name, predictions in judges.items()}


def citation_gate(halo_dir: Path, cite_path: Path) -> dict:
    """H6 with formatting-only gate failures repaired, why quotes failed, and H6's statistical power."""
    items = load_items(halo_dir)
    judgments = load_local(cite_path)
    sources = {r["item_id"]: render_evidence(r["input_context"]) for r in read_jsonl_gz(halo_dir / VALIDATION_PATH)}
    approved = [i for i in items if judgments[i.item_id].verdict == ACCEPT]
    good = np.array([i.gold_verdict == ACCEPT for i in approved])
    clusters = [i.instance for i in approved]

    def gap(passed: np.ndarray) -> dict:
        def statistic(idx):
            kept, dropped = idx[passed[idx]], idx[~passed[idx]]
            return float(good[kept].mean() - good[dropped].mean()) if len(kept) and len(dropped) else None
        return {**grouped_bootstrap(clusters, statistic), "n_pass": int(passed.sum()), "n_fail": int((~passed).sum())}

    pairs = [(judgments[i.item_id].quotes, sources[i.item_id]) for i in approved]
    registered = np.array([passes_gate(q, s) for q, s in pairs])
    reasons = Counter(
        quote_failure(quote, source)
        for (quotes, source), ok in zip(pairs, registered) if not ok
        for quote in quotes if not quote_found(quote, normalize(source))
    )
    n_bad = sum(i.gold_verdict != ACCEPT for i in items)
    return {
        "H5_observed_reduction": float((~good & ~registered).sum() / n_bad),
        "H5_random_overrule_reduction": random_overrule_reduction(
            float((~good).sum() / n_bad), float((~registered).mean())),
        "H6_registered_gate": gap(registered),
        "H6_format_tolerant_gate": gap(np.array([passes_format_tolerant(q, s) for q, s in pairs])),
        "failed_quotes_by_reason": dict(reasons),
        "H6_power": two_group_power(int(registered.sum()), int((~registered).sum()), H6_MIN_GAP),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--halo-dir", type=Path, required=True, help="Path to a clone of CedricPei/HALO")
    parser.add_argument("--cite-run", type=Path, default=Path("results/local_judge/cite.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/robustness.json"))
    args = parser.parse_args()
    if not args.cite_run.exists():
        sys.exit(f"{args.cite_run} not found; run scripts/run_local_judge.py --condition cite first")

    results = {
        **judge_reports(args.halo_dir),
        "scenario_overlap": scenario_overlap(args.halo_dir),
        "H1b_balanced_accuracy_gap": action_level_gaps(args.halo_dir),
        "citation_gate": citation_gate(args.halo_dir, args.cite_run),
    }
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {args.out} ({len(results['runs'])} runs, {len(results['excluded_runs'])} excluded)")


if __name__ == "__main__":
    main()
