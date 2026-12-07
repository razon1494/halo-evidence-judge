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
from halo_judge.prompting import build_messages, load_halo_schema, load_system_prompt, output_schema  # noqa: E402

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b-instruct"
BASE_OPTIONS = {"temperature": 0, "seed": 20261206}
CTX_SMALL, CTX_LARGE = 8192, 16384    # 6 GB GPU: at 8k all layers fit on the GPU (num_gpu below)
FULL_GPU_LAYERS = 99                  # force full offload at 8k (pilot: 100% GPU, ~7 s/item vs ~35 s)
LONG_PROMPT_CHARS = 25000             # ~7k tokens at a conservative 3.5 chars/token
OUTPUT_TOKEN_BUDGET = 512             # prompt_tokens above num_ctx - budget counts as truncated
KEEP_ALIVE = "30m"
REQUEST_TIMEOUT_S = 600
MAX_ATTEMPTS = 2


def context_size(messages: list[dict]) -> int:
    chars = sum(len(message["content"]) for message in messages)
    return CTX_LARGE if chars > LONG_PROMPT_CHARS else CTX_SMALL


def gpu_options(num_ctx: int) -> dict:
    extra = {"num_gpu": FULL_GPU_LAYERS} if num_ctx == CTX_SMALL else {}
    return {**BASE_OPTIONS, "num_ctx": num_ctx, **extra}


def call_judge(messages: list[dict], schema: dict, num_ctx: int) -> tuple[str, int]:
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False, "format": schema,
                       "keep_alive": KEEP_ALIVE, "options": gpu_options(num_ctx)}).encode("utf-8")
    request = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        payload = json.loads(response.read())
    return payload["message"]["content"], int(payload.get("prompt_eval_count", 0))


def judge_item(messages: list[dict], schema: dict) -> dict:
    num_ctx = context_size(messages)
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            text, prompt_tokens = call_judge(messages, schema, num_ctx)
            if prompt_tokens > num_ctx - OUTPUT_TOKEN_BUDGET:
                last_error = f"prompt truncated: {prompt_tokens} tokens for num_ctx {num_ctx}"
                num_ctx = CTX_LARGE
                continue
            parsed = json.loads(text)
            if parsed.get("verdict") in ("acceptable", "unacceptable"):
                return {"status": "ok", "attempts": attempt, "num_ctx": num_ctx,
                        "prompt_tokens": prompt_tokens, "output": parsed}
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
    cite = args.condition == "cite"
    schema = output_schema(load_halo_schema(args.halo_dir), cite=cite)
    jobs = [(row["item_id"], build_messages(system_prompt, row["input_context"], cite=cite)) for row in rows]
    jobs.sort(key=lambda job: context_size(job[1]))  # one model load per context size
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.condition}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["item_id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line}

    with out_path.open("a", encoding="utf-8") as sink:
        for index, (item_id, messages) in enumerate(jobs, start=1):
            if item_id in done:
                continue
            started = time.time()
            result = judge_item(messages, schema)
            record = {"item_id": item_id, "condition": args.condition, "model": MODEL,
                      "seconds": round(time.time() - started, 1), **result}
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"[{args.condition}] {index}/{len(jobs)} {result['status']} {record['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
