"""Run the pre-registered RQ3 analyses (H5-H7 + exploratory) and write results/rq3.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from halo_judge.data import VALIDATION_PATH, load_all, read_jsonl_gz  # noqa: E402
from halo_judge.rq3 import load_local, run_rq3  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--halo-dir", type=Path, required=True, help="Path to a clone of CedricPei/HALO")
    parser.add_argument("--runs", type=Path, default=Path("results/local_judge"))
    parser.add_argument("--out", type=Path, default=Path("results/rq3.json"))
    args = parser.parse_args()

    items, halo = load_all(args.halo_dir)
    contexts = {row["item_id"]: row["input_context"] for row in read_jsonl_gz(args.halo_dir / VALIDATION_PATH)}
    c0, c1 = load_local(args.runs / "plain.jsonl"), load_local(args.runs / "cite.jsonl")
    missing = [i.item_id for i in items if i.item_id not in c0 or i.item_id not in c1]
    if missing:
        sys.exit(f"{len(missing)} items lack a local-judge record; finish the runs first")
    results = run_rq3(items, contexts, c0, c1, halo)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
