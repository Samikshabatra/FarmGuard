"""Leak-free train/val/test split by camera location.

Frames from one camera share background, lighting and often the same individual animal. A random
split would put near-duplicates in train and test and inflate scores, so whole locations
(``group``) go to exactly one split. Assignment is greedy stratified: each location goes to the
split whose per-class target is furthest from being met.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")


def assign_group_splits(
    df: pd.DataFrame,
    fractions: dict[str, float],
    seed: int,
    class_col: str = "fg_class",
    group_col: str = "group",
) -> pd.Series:
    """Return a split name per row so that no group spans two splits.

    Args:
        df: Rows with a class column and a group (location) column.
        fractions: ``{"train": .7, "val": .15, "test": .15}``.
        seed: Seed for tie-breaking order (documented in the run metrics).
        class_col: Column holding the class label.
        group_col: Column holding the location/group id.

    Returns:
        Series aligned with ``df`` holding ``train`` / ``val`` / ``test``.
    """
    counts = pd.crosstab(df[group_col], df[class_col])
    classes = counts.columns
    totals = counts.sum(axis=0).to_numpy(dtype=float)
    frac = np.array([fractions[s] for s in SPLITS], dtype=float)
    frac /= frac.sum()
    targets = frac[:, None] * totals[None, :]
    current = np.zeros_like(targets)

    rng = np.random.default_rng(seed)
    order = counts.index.to_numpy()[rng.permutation(len(counts))]
    # Big locations first (stable for ties thanks to the shuffle) => smoother balance.
    sizes = counts.loc[order].sum(axis=1).to_numpy()
    order = order[np.argsort(-sizes, kind="stable")]

    assignment: dict[object, str] = {}
    safe_totals = np.where(totals > 0, totals, 1.0)
    for g in order:
        c = counts.loc[g, classes].to_numpy(dtype=float)
        need = ((targets - current) / safe_totals[None, :]) @ c  # weighted deficit per split
        best = int(np.argmax(need))
        assignment[g] = SPLITS[best]
        current[best] += c
    return df[group_col].map(assignment)


def check_split(
    df: pd.DataFrame, min_per_class: int, class_col: str = "fg_class", group_col: str = "group"
) -> list[str]:
    """Return human-readable problems (leakage or too-small eval classes); empty = OK."""
    problems: list[str] = []
    spans = df.groupby(group_col)["split"].nunique()
    leaked = spans[spans > 1]
    if len(leaked):
        problems.append(f"{len(leaked)} locations appear in more than one split")
    table = pd.crosstab(df[class_col], df["split"])
    for split in ("val", "test"):
        if split not in table.columns:
            problems.append(f"split '{split}' is empty")
            continue
        for cls, n in table[split].items():
            if n < min_per_class:
                problems.append(f"{split}/{cls}: only {n} images (< {min_per_class})")
    return problems
