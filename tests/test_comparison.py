import numpy as np
import pandas as pd
import pytest

from rocky_advanced.core.analysis import compare_series


def test_compare_series_aligns_different_time_steps():
    left = pd.DataFrame({"Time_s": [0.0, 1.0, 2.0], "Value": [1.0, 2.0, 3.0]})
    right = pd.DataFrame({"time": [0.0, 0.9, 2.1], "Value": [1.5, 2.5, 2.5]})
    result = compare_series(left, right, "Value")
    assert result["difference"].to_list() == pytest.approx([0.5, 0.5, -0.5])
    assert np.isfinite(result["difference_pct"]).all()


def test_compare_series_falls_back_to_sample_index():
    left = pd.DataFrame({"A": [1.0, 2.0, 3.0]})
    right = pd.DataFrame({"A": [1.5, 1.5, 2.0]})
    result = compare_series(left, right, "A")
    assert result["x"].to_list() == [0, 1, 2]
    assert result["difference"].to_list() == pytest.approx([0.5, -0.5, -1.0])
