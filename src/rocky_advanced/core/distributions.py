"""Generic statistical distributions for numeric simulation fields."""
from __future__ import annotations

import numpy as np
import pandas as pd


def numeric_distribution(
    values,
    *,
    bins: int = 30,
    weights=None,
) -> tuple[pd.DataFrame, dict[str, float | int | bool]]:
    """Build a histogram for any finite numeric variable.

    The value may be positive, negative, or zero. Optional non-negative weights
    support mass-, volume-, probability-, or user-defined weighted histograms.
    No physical meaning or unit is inferred from the source column name.
    """
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError("bins must be a positive integer")

    value_array = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    if weights is None:
        weight_array = np.ones(len(value_array), dtype=float)
        weighted = False
    else:
        weight_array = pd.to_numeric(pd.Series(weights), errors="coerce").to_numpy(dtype=float)
        if len(weight_array) != len(value_array):
            raise ValueError("weights must have the same number of rows as values")
        if np.any(np.isfinite(weight_array) & (weight_array < 0)):
            raise ValueError("weights must be non-negative")
        weighted = True

    valid = np.isfinite(value_array) & np.isfinite(weight_array)
    x = value_array[valid]
    w = weight_array[valid]
    excluded = int(len(value_array) - len(x))
    if not len(x):
        raise ValueError("No finite numeric values are available for the distribution")

    counts, edges = np.histogram(x, bins=bins)
    weight_sums, _ = np.histogram(x, bins=edges, weights=w)
    total_weight = float(weight_sums.sum())
    count_pct = counts.astype(float) / len(x) * 100.0
    count_cumulative_pct = np.cumsum(count_pct)
    if total_weight > 0:
        weight_pct = weight_sums / total_weight * 100.0
        weight_cumulative_pct = np.cumsum(weight_pct)
    else:
        weight_pct = np.full(len(weight_sums), np.nan, dtype=float)
        weight_cumulative_pct = np.full(len(weight_sums), np.nan, dtype=float)

    table = pd.DataFrame({
        "bin": np.arange(len(counts), dtype=np.int64),
        "lower": edges[:-1],
        "upper": edges[1:],
        "center": (edges[:-1] + edges[1:]) / 2.0,
        "count": counts.astype(np.int64),
        "count_fraction_pct": count_pct,
        "cumulative_count_pct": count_cumulative_pct,
        "weight_sum": weight_sums,
        "weighted_fraction_pct": weight_pct,
        "cumulative_weighted_pct": weight_cumulative_pct,
    })
    summary: dict[str, float | int | bool] = {
        "input_rows": int(len(value_array)),
        "valid_rows": int(len(x)),
        "excluded_rows": excluded,
        "bins": int(len(counts)),
        "minimum": float(np.min(x)),
        "maximum": float(np.max(x)),
        "mean": float(np.mean(x)),
        "standard_deviation": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "total_weight": total_weight,
        "weighted": weighted,
        "weight_fraction_available": bool(total_weight > 0),
    }
    return table, summary
