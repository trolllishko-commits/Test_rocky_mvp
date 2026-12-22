import numpy as np
import pandas as pd
import pytest

from rocky_advanced.core.profiling import (
    dataset_profile_summary,
    profile_field,
    profile_frame,
)


def test_numeric_field_profile_reports_distribution_and_nonfinite_counts():
    field = pd.Series([1.0, 2.0, 3.0, np.nan, np.inf], name="stress")
    result = profile_field(field)
    assert result["kind"] == "numeric"
    assert result["rows"] == 5
    assert result["missing"] == 1
    assert result["finite"] == 3
    assert result["non_finite"] == 1
    assert result["min"] == pytest.approx(1.0)
    assert result["median"] == pytest.approx(2.0)
    assert result["max"] == pytest.approx(3.0)


def test_categorical_profile_reports_top_value_and_unique_count():
    frame = pd.DataFrame({"material": ["steel", "steel", "aluminium", None]})
    row = profile_frame(frame).iloc[0]
    assert row["kind"] == "categorical"
    assert row["unique"] == 2
    assert row["top"] == "steel"
    assert row["top_count"] == 2
    assert row["sample"] == "steel | aluminium"


def test_boolean_profile_reports_true_and_false_counts():
    result = profile_field(pd.Series([True, False, True, None], dtype="boolean", name="active"))
    assert result["kind"] == "boolean"
    assert result["true_count"] == 2
    assert result["false_count"] == 1


def test_dataset_summary_counts_missing_duplicate_rows_and_memory():
    frame = pd.DataFrame({"x": [1.0, 1.0, np.nan], "tag": ["a", "a", "b"]})
    result = dataset_profile_summary(frame)
    assert result["rows"] == 3
    assert result["columns"] == 2
    assert result["missing_cells"] == 1
    assert result["duplicate_rows"] == 1
    assert result["numeric_columns"] == 1
    assert result["memory_bytes"] > 0


def test_profile_frame_empty_and_duplicate_columns():
    assert profile_frame(pd.DataFrame()).empty
    duplicate = pd.DataFrame([[1, 2]], columns=["x", "x"])
    with pytest.raises(ValueError, match="duplicate column names"):
        profile_frame(duplicate)


def test_profile_field_with_only_missing_values():
    result = profile_field(pd.Series([None, None], name="empty"))
    assert result["kind"] == "empty"
    assert result["valid"] == 0
    assert result["missing_pct"] == pytest.approx(100.0)
