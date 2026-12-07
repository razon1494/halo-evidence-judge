"""Accuracy and scenario-grouped bootstrap confidence intervals."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 20261206


def accuracy(correct: Sequence[bool]) -> float | None:
    return float(np.mean(correct)) if len(correct) else None


def grouped_bootstrap(
    groups: Sequence[str],
    statistic: Callable[[np.ndarray], float | None],
    repeats: int = BOOTSTRAP_REPEATS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | None]:
    """Resample whole groups with replacement; statistic receives item indices."""
    group_names = sorted(set(groups))
    members = {name: np.flatnonzero(np.asarray(groups) == name) for name in group_names}
    rng = np.random.default_rng(seed)
    point = statistic(np.arange(len(groups)))
    draws = []
    for _ in range(repeats):
        chosen = rng.choice(len(group_names), size=len(group_names), replace=True)
        indices = np.concatenate([members[group_names[i]] for i in chosen])
        value = statistic(indices)
        if value is not None:
            draws.append(value)
    if not draws:
        return {"point": point, "low": None, "high": None}
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"point": point, "low": float(low), "high": float(high)}
