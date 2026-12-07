"""Run the pre-registered analyses H1-H4 and write results/analysis.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from halo_judge.analysis import run_h1, run_h2, run_h3, run_h4  # noqa: E402
from halo_judge.data import load_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--halo-dir", type=Path, required=True, help="Path to a clone of CedricPei/HALO")
    parser.add_argument("--out", type=Path, default=Path("results/analysis.json"))
    args = parser.parse_args()
    if not (args.halo_dir / "outputs").is_dir():
        sys.exit(f"{args.halo_dir} does not look like a HALO clone (no outputs/ folder)")

    items, judges = load_all(args.halo_dir)
    results = {
        "n_items": len(items),
        "judges": list(judges),
        "H1": run_h1(items, judges),
        "H2": run_h2(items, judges),
        "H3": run_h3(items, judges),
        "H4": run_h4(items, judges),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {args.out} ({len(items)} items, {len(judges)} judges)")


if __name__ == "__main__":
    main()
