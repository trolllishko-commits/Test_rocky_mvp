"""Generic, source-independent profiling for tabular simulation datasets."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _safe_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return str(value)


def profile_field(series: pd.Series) -> dict[str, Any]:
    """Summarize one field without assuming its physical meaning or units."""
    total = int(len(series))
    missing = int(series.isna().sum())
    present = series.dropna()
    unique = int(present.nunique(dropna=True))
    memory = int(series.memory_usage(index=False, deep=True))
    result: dict[str, Any] = {
        "field": str(series.name),
        "dtype": str(series.dtype),
        "rows": total,
        "valid": int(total - missing),
        "missing": missing,
        "missing_pct": (missing / total * 100.0) if total else 0.0,
        "unique": unique,
        "unique_pct": (unique / (total - missing) * 100.0) if total > missing else 0.0,
        "memory_bytes": memory,
        "kind": "other",
        "finite": None,
        "min": None,
        "p01": None,
        "mean": None,
        "std": None,
        "median": None,
        "p99": None,
        "max": None,
        "top": None,
        "top_count": None,
    }
    if present.empty:
        result["kind"] = "empty"
        return result

    if pd.api.types.is_bool_dtype(series.dtype):
        result["kind"] = "boolean"
        counts = present.value_counts(dropna=True)
        result["top"] = _safe_scalar(counts.index[0])
        result["top_count"] = int(counts.iloc[0])
        result["true_count"] = int(present.sum())
        result["false_count"] = int((~present).sum())
        return result

    if pd.api.types.is_numeric_dtype(series.dtype):
        values = pd.to_numeric(present, errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        result["kind"] = "numeric"
        result["finite"] = int(len(finite))
        result["non_finite"] = int(len(values) - len(finite))
        if not len(finite):
            return result
        q01, q25, q50, q75, q99 = np.quantile(
            finite, [0.01, 0.25, 0.50, 0.75, 0.99]
        )
        result.update({
            "min": float(np.min(finite)),
            "p01": float(q01),
            "q25": float(q25),
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
            "median": float(q50),
            "q75": float(q75),
            "p99": float(q99),
            "max": float(np.max(finite)),
        })
        return result

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        result["kind"] = "datetime"
        result["min"] = _safe_scalar(present.min())
        result["max"] = _safe_scalar(present.max())
        return result

    result["kind"] = "categorical" if unique <= max(100, int(math.sqrt(max(total, 1)))) else "text"
    counts = present.astype("string").value_counts(dropna=True)
    if not counts.empty:
        result["top"] = str(counts.index[0])[:160]
        result["top_count"] = int(counts.iloc[0])
    result["sample"] = " | ".join(
        str(value)[:80]
        for value in present.astype("string").drop_duplicates().head(3)
    )
    return result


def profile_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per field, including quality, distribution and memory metrics."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("profile_frame expects a pandas DataFrame")
    if frame.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names; rename them before profiling")
    if frame.empty and len(frame.columns) == 0:
        return pd.DataFrame(columns=[
            "field", "dtype", "rows", "valid", "missing", "missing_pct",
            "unique", "unique_pct", "memory_bytes", "kind", "finite",
            "non_finite", "min", "p01", "q25", "mean", "std",
            "median", "q75", "p99", "max", "top", "top_count", "sample",
        ])
    records = [profile_field(frame[column].rename(str(column))) for column in frame.columns]
    return pd.DataFrame.from_records(records)


def dataset_profile_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize table-wide completeness, duplicate rows and memory footprint."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("dataset_profile_summary expects a pandas DataFrame")
    rows, columns = frame.shape
    missing_cells = int(frame.isna().to_numpy().sum()) if rows and columns else 0
    cells = int(rows * columns)
    duplicate_rows = int(frame.duplicated().sum()) if rows else 0
    memory = int(frame.memory_usage(index=True, deep=True).sum())
    return {
        "rows": int(rows),
        "columns": int(columns),
        "cells": cells,
        "missing_cells": missing_cells,
        "missing_pct": (missing_cells / cells * 100.0) if cells else 0.0,
        "duplicate_rows": duplicate_rows,
        "duplicate_rows_pct": (duplicate_rows / rows * 100.0) if rows else 0.0,
        "memory_bytes": memory,
        "memory_mib": memory / (1024.0 ** 2),
        "numeric_columns": int(len(frame.select_dtypes(include="number").columns)),
        "categorical_columns": int(sum(
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_categorical_dtype(dtype)
            for dtype in frame.dtypes
        )),
    }
