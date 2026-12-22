import numpy as np
import pandas as pd
import pytest

from rocky_advanced.core.distributions import numeric_distribution


def test_distribution_supports_negative_zero_and_positive_values():
    table, summary = numeric_distribution([-3.0, -1.0, 0.0, 1.0, 5.0], bins=5)
    assert int(table["count"].sum()) == 5
    assert summary["minimum"] == pytest.approx(-3.0)
    assert summary["maximum"] == pytest.approx(5.0)
    assert table["count_fraction_pct"].sum() == pytest.approx(100.0)
    assert table["cumulative_count_pct"].iloc[-1] == pytest.approx(100.0)


def test_weighted_distribution_reports_weight_share_and_cumulative_share():
    table, summary = numeric_distribution(
        [1.0, 2.0, 3.0, 4.0],
        bins=2,
        weights=[10.0, 10.0, 1.0, 1.0],
    )
    assert summary["weighted"] is True
    assert table["weight_sum"].tolist() == pytest.approx([20.0, 2.0])
    assert table["weighted_fraction_pct"].tolist() == pytest.approx([100 * 20 / 22, 100 * 2 / 22])
    assert table["cumulative_weighted_pct"].iloc[-1] == pytest.approx(100.0)


def test_distribution_excludes_nonfinite_values_and_weights():
    table, summary = numeric_distribution(
        [1.0, np.nan, 3.0, np.inf, 5.0],
        bins=2,
        weights=[1.0, 2.0, np.inf, 4.0, 2.0],
    )
    assert summary["input_rows"] == 5
    assert summary["valid_rows"] == 2
    assert summary["excluded_rows"] == 3
    assert int(table["count"].sum()) == 2


def test_distribution_rejects_mismatched_or_negative_weights():
    with pytest.raises(ValueError, match="same number"):
        numeric_distribution([1.0, 2.0], weights=[1.0])
    with pytest.raises(ValueError, match="non-negative"):
        numeric_distribution([1.0, 2.0], weights=[1.0, -1.0])


def test_distribution_rejects_empty_nonfinite_data():
    with pytest.raises(ValueError, match="No finite"):
        numeric_distribution([np.nan, np.inf], bins=5)


def test_distribution_rejects_invalid_bin_count():
    with pytest.raises(ValueError, match="positive integer"):
        numeric_distribution([1.0, 2.0], bins=0)
    with pytest.raises(ValueError, match="positive integer"):
        numeric_distribution([1.0, 2.0], bins=2.5)


def test_distribution_on_constant_field_returns_a_valid_histogram():
    table, summary = numeric_distribution([7.0] * 8, bins=4)
    assert int(table["count"].sum()) == 8
    assert summary["minimum"] == pytest.approx(7.0)
    assert summary["maximum"] == pytest.approx(7.0)
    assert table["count_fraction_pct"].sum() == pytest.approx(100.0)
