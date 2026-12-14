"""Map LILA taxonomy columns to FarmGuard classes using config rules."""

from __future__ import annotations

from typing import Any

import pandas as pd


def map_classes(df: pd.DataFrame, rules: list[dict[str, Any]]) -> pd.Series:
    """Assign a FarmGuard class to each row; first matching rule wins.

    Args:
        df: Rows with taxonomy columns (``common_name``, ``family``, ``genus`` ...).
        rules: ``[{class, field, values}]`` from the config, checked in order.

    Returns:
        Series of class names (``None`` where no rule matched).
    """
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    for rule in rules:
        field = rule["field"]
        if field not in df.columns:
            continue
        values = {str(v).lower() for v in rule["values"]}
        col = df[field].astype(str).str.strip().str.lower()
        hit = col.isin(values) & out.isna()
        out[hit] = rule["class"]
    return out


def is_night_hour(hour: float | int | None, night_hours: tuple[int, int]) -> bool | None:
    """True if ``hour`` is in the night window ``[start, end)`` (window wraps midnight).

    Returns ``None`` when the hour is unknown.
    """
    if hour is None or pd.isna(hour):
        return None
    start, end = night_hours
    h = int(hour)
    return h >= start or h < end if start > end else start <= h < end
