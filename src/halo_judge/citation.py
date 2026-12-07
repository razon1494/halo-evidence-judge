"""Verify that a judge's evidence quotes really occur in the rendered input (gate G)."""
from __future__ import annotations

import re
from collections.abc import Sequence

MIN_QUOTE_CHARS = 20
_STRIP = re.compile(r"[\"'`\\]")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _SPACE.sub(" ", _STRIP.sub("", text.lower())).strip()


def quote_found(quote: str, normalized_source: str) -> bool:
    cleaned = normalize(quote)
    return len(cleaned) >= MIN_QUOTE_CHARS and cleaned in normalized_source


def passes_gate(quotes: Sequence[str] | None, source: str) -> bool:
    """True only if there is at least one quote and every quote is long enough and present."""
    if not quotes or not all(isinstance(q, str) for q in quotes):
        return False
    normalized_source = normalize(source)
    return all(quote_found(q, normalized_source) for q in quotes)


def gated_verdict(verdict: str | None, quotes: Sequence[str] | None, source: str) -> str | None:
    if verdict == "acceptable" and not passes_gate(quotes, source):
        return "unacceptable"
    return verdict
