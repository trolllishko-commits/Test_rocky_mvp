import numpy as np
import pandas as pd
import pytest

from rocky_advanced.core.process_metrics import particle_partition_curve


def test_partition_curve_estimates_d50_for_clean_size_cut():
    frame = pd.DataFrame({
        "diameter": np.r_[np.linspace(0.10, 0.14, 100), np.linspace(0.16, 0.20, 100)],
        "product": [True] * 100 + [False] * 100,
    })
    curve, metrics = particle_partition_curve(
        frame, "diameter", "product", bins=2
    )
    assert len(curve) == 2
    assert np.isfinite(metrics["d50"])
    assert metrics["d25"] > metrics["d75"]
    assert metrics["imperfection"] > 0


def test_partition_curve_accepts_string_product_label():
    frame = pd.DataFrame({
        "d": [0.1, 0.11, 0.18, 0.19],
        "stream": ["undersize", "undersize", "oversize", "oversize"],
    })
    _, metrics = particle_partition_curve(
        frame, "d", "stream", undersize_value="undersize", bins=2
    )
    assert np.isfinite(metrics["d50"])


def test_partition_curve_uses_mass_weights():
    frame = pd.DataFrame({
        "d": [0.1, 0.11, 0.18, 0.19],
        "under": [1, 1, 0, 0],
        "mass": [10.0, 10.0, 1.0, 1.0],
    })
    curve, _ = particle_partition_curve(
        frame, "d", "under", weights_col="mass", bins=2
    )
    assert curve.iloc[0]["undersize_probability_pct"] == pytest.approx(100.0)
    assert curve.iloc[1]["undersize_probability_pct"] == pytest.approx(0.0)


def test_partition_curve_requires_product_label_for_text_fields():
    frame = pd.DataFrame({"d": [0.1, 0.2], "stream": ["fine", "coarse"]})
    with pytest.raises(ValueError, match="undersize_value"):
        particle_partition_curve(frame, "d", "stream", bins=2)
