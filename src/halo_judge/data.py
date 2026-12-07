"""Load HALO validation items and the saved judge predictions into flat records."""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

VALIDATION_PATH = Path("outputs/judge_bench_v4/validation.jsonl.gz")
JUDGE_RUNS = {
    "9B-base": Path("outputs/judge_bench_v4/runs/qwen3.5-9b-base"),
    "9B-SFT": Path("outputs/judge_bench_v4/runs/qwen3.5-9b-sft"),
    "4B-base": Path("outputs/judge_bench_v4_qwen35_4b/runs/qwen3.5-4b-base"),
    "4B-SFT": Path("outputs/judge_bench_v4_qwen35_4b/runs/qwen3.5-4b-sft"),
}
ITEM_ID_PATTERN = re.compile(
    r"^\d{8}T\d+Z-(?P<model>.+)-(?P<instance>[a-z_]+_\d{2})-"
    r"(?P<scenario>(?P<need>[a-z]+)_\d+)/(?P<event>event\d+)$"
)


@dataclass(frozen=True)
class Item:
    item_id: str
    source_model: str
    instance: str
    scenario: str
    need: str
    level: str
    gold_verdict: str
    gold_timing: str
    gold_intensity: str | None
    gold_dims: tuple[str, ...]

    @property
    def group(self) -> str:
        """Scenario identifier used for grouped bootstrap resampling."""
        return f"{self.instance}/{self.scenario}"


@dataclass(frozen=True)
class Prediction:
    verdict: str | None
    consistent: bool | None


def read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_item_id(item_id: str) -> dict[str, str]:
    match = ITEM_ID_PATTERN.match(item_id)
    if match is None:
        raise ValueError(f"Unrecognised HALO item id: {item_id!r}")
    return match.groupdict()


def _to_item(row: dict) -> Item:
    parts = parse_item_id(row["item_id"])
    gold = row["gold"]
    return Item(
        item_id=row["item_id"],
        source_model=parts["model"],
        instance=parts["instance"],
        scenario=parts["scenario"],
        need=parts["need"],
        level=gold["action_intensity"],
        gold_verdict=gold["verdict"],
        gold_timing=gold["timing"],
        gold_intensity=gold.get("intensity"),
        gold_dims=tuple(gold.get("rejection_dimensions") or ()),
    )


def load_items(halo_dir: Path) -> list[Item]:
    return [_to_item(row) for row in read_jsonl_gz(halo_dir / VALIDATION_PATH)]


def load_predictions(halo_dir: Path, run_dir: Path) -> dict[str, Prediction]:
    predictions = {}
    for row in read_jsonl_gz(halo_dir / run_dir / "predictions.jsonl.gz"):
        body = row.get("prediction") or {}
        predictions[row["item_id"]] = Prediction(
            verdict=body.get("verdict"),
            consistent=row.get("diagnostic_consistency"),
        )
    return predictions


def load_all(halo_dir: Path) -> tuple[list[Item], dict[str, dict[str, Prediction]]]:
    """Load items and every judge's predictions, checking they cover the same items."""
    items = load_items(halo_dir)
    expected = {item.item_id for item in items}
    judges = {}
    for name, run_dir in JUDGE_RUNS.items():
        predictions = load_predictions(halo_dir, run_dir)
        if set(predictions) != expected:
            raise ValueError(f"Judge {name} does not cover the same {len(expected)} items")
        judges[name] = predictions
    return items, judges
