"""Run the local Ollama judge on HALO's 400 validation items (conditions C0 plain, C1 cite).

Resumable: finished items are kept in results/local_judge/<condition>.jsonl (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from halo_judge.data import VALIDATION_PATH, read_jsonl_gz  # noqa: E402
from halo_judge.prompting import build_messages, load_system_prompt  # noqa: E402

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b-instruct"
OPTIONS = {"temperature": 0, "seed": 20261206, "num_ctx": 16384}
REQUEST_TIMEOUT_S = 600
MAX_ATTEMPTS = 2


def call_judge(messages: list[dict]) -> str:
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False,
                       "format": "json", "options": OPTIONS}).encode("utf-8")
    request = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return json.loads(response.read())["message"]["content"]


def judge_item(messages: list[dict]) -> dict:
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            text = call_judge(messages)
            parsed = json.loads(text)
            if parsed.get("verdict") in ("acceptable", "unacceptable"):
                return {"status": "ok", "attempts": attempt, "output": parsed}
            last_error = f"invalid verdict: {parsed.get('verdict')!r}"
        except (json.JSONDecodeError, urllib.error.URLError, TimeoutError, KeyError) as error:
            last_error = f"{type(error).__name__}: {error}"
    return {"status": "failed", "attempts": MAX_ATTEMPTS, "error": last_error, "output": None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--halo-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=["plain", "cite"], required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/local_judge"))
    parser.add_argument("--limit", type=int, default=None, help="Only the first N items (smoke test)")
    args = parser.parse_args()

    rows = read_jsonl_gz(args.halo_dir / VALIDATION_PATH)[: args.limit]
    system_prompt = load_system_prompt(args.halo_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.condition}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["item_id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line}

    with out_path.open("a", encoding="utf-8") as sink:
        for index, row in enumerate(rows, start=1):
            if row["item_id"] in done:
                continue
            started = time.time()
            messages = build_messages(system_prompt, row["input_context"], cite=args.condition == "cite")
            result = judge_item(messages)
            record = {"item_id": row["item_id"], "condition": args.condition, "model": MODEL,
                      "seconds": round(time.time() - started, 1), **result}
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"[{args.condition}] {index}/{len(rows)} {result['status']} {record['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
