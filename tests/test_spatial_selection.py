import numpy as np
import pandas as pd
import pytest

from rocky_advanced.core.spatial_selection import SpatialSelection


def sample_frame():
    return pd.DataFrame({
        "particle_id": [1, 2, 3, 4, 5],
        "x": [0.0, 1.0, 2.0, 0.0, np.nan],
        "y": [0.0, 0.0, 0.0, 2.0, 0.0],
        "z": [0.0, 0.0, 0.0, 0.0, 0.0],
    })


def test_box_selection_includes_boundaries_and_preserves_input():
    frame = sample_frame()
    selection = SpatialSelection(
        "box", "box", ["x", "y", "z"],
        {"lower": [0, 0, -1], "upper": [1, 1, 1]},
    )
    result = selection.apply(frame)
    assert result["particle_id"].tolist() == [1, 2]
    assert len(frame) == 5


def test_sphere_selection_uses_euclidean_distance():
    selection = SpatialSelection(
        "sphere", "sphere", ["x", "y", "z"],
        {"center": [0, 0, 0], "radius": 1.0},
    )
    result = selection.apply(sample_frame())
    assert result["particle_id"].tolist() == [1, 2]


def test_cylinder_selection_uses_finite_axial_range_and_radial_distance():
    selection = SpatialSelection(
        "cylinder", "cylinder", ["x", "y", "z"],
        {
            "origin": [0, 0, 0], "axis": [0, 0, 1],
            "radius": 1.1, "axial_min": -0.5, "axial_max": 0.5,
        },
    )
    result = selection.apply(sample_frame())
    assert result["particle_id"].tolist() == [1, 2]


def test_plane_selection_selects_one_half_space():
    selection = SpatialSelection(
        "positive side", "plane", ["x", "y", "z"],
        {"origin": [1, 0, 0], "normal": [1, 0, 0], "side": "positive"},
    )
    result = selection.apply(sample_frame())
    assert result["particle_id"].tolist() == [2, 3, 4]


def test_selection_rejects_zero_normal_and_negative_radius():
    with pytest.raises(ValueError, match="normal cannot be zero"):
        SpatialSelection(
            "bad", "plane", ["x", "y", "z"],
            {"origin": [0, 0, 0], "normal": [0, 0, 0]},
        ).apply(sample_frame())
    with pytest.raises(ValueError, match="radius must be positive"):
        SpatialSelection(
            "bad", "sphere", ["x", "y", "z"],
            {"center": [0, 0, 0], "radius": 0},
        ).apply(sample_frame())


def test_spatial_selection_json_roundtrip():
    original = SpatialSelection(
        "ROI sphere", "sphere", ["x", "y", "z"],
        {"center": [1, 2, 3], "radius": 0.5},
    )
    restored = SpatialSelection.from_dict(original.to_dict())
    assert restored == original
