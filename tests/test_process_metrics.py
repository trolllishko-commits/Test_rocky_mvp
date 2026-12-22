import numpy as np
import pandas as pd
import pytest

from rocky_advanced.core.process_metrics import (
    mass_flow_rate,
    particle_plane_crossings,
    residence_times,
    segregation_profile,
)


def test_plane_crossings_interpolate_crossing_time_and_direction():
    frame = pd.DataFrame({
        "id": [1, 1, 2, 2],
        "t": [0.0, 2.0, 0.0, 2.0],
        "x": [-1.0, 1.0, 1.0, -1.0],
        "y": [0.0, 0.0, 0.0, 0.0],
        "z": [0.0, 0.0, 0.0, 0.0],
    })
    events = particle_plane_crossings(
        frame, "id", "t", "x", "y", "z",
        plane_point=(0, 0, 0), plane_normal=(1, 0, 0),
        particle_mass_kg=0.25,
    )
    assert len(events) == 2
    assert np.allclose(events["time_s"], [1.0, 1.0])
    assert set(events["direction"]) == {-1, 1}
    assert np.allclose(events["mass_kg"], 0.25)


def test_mass_flow_rate_bins_crossing_mass():
    events = pd.DataFrame({
        "time_s": [0.2, 0.5, 1.2, 1.8],
        "mass_kg": [1.0, 2.0, 3.0, 4.0],
        "direction": [1, 1, 1, -1],
    })
    result = mass_flow_rate(events, bin_width_s=1.0)
    assert result["mass_kg"].tolist() == pytest.approx([3.0, 3.0])
    assert result["mass_flow_kg_s"].tolist() == pytest.approx([3.0, 3.0])


def test_residence_time_pairs_inlet_with_later_outlet():
    inlet = pd.DataFrame({
        "id": [1, 2], "time_s": [1.0, 2.0], "direction": [1, 1]
    })
    outlet = pd.DataFrame({
        "id": [1, 1, 2], "time_s": [0.5, 4.0, 7.0], "direction": [1, 1, 1]
    })
    result = residence_times(inlet, outlet, "id")
    assert result["residence_time_s"].tolist() == pytest.approx([3.0, 5.0])


def test_segregation_profile_returns_zero_for_uniform_size():
    frame = pd.DataFrame({"x": np.linspace(0, 1, 100), "d": np.full(100, 0.001)})
    profile, metrics = segregation_profile(frame, "x", "d", bins=5)
    assert len(profile) == 5
    assert metrics["segregation_index_pct"] == pytest.approx(0.0)


def test_segregation_index_increases_for_spatial_size_gradient():
    frame = pd.DataFrame({
        "x": np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)],
        "d": np.r_[np.full(50, 0.001), np.full(50, 0.003)],
    })
    _, metrics = segregation_profile(frame, "x", "d", bins=2)
    assert metrics["segregation_index_pct"] > 20


def test_plane_crossings_requires_exactly_one_mass_input():
    frame = pd.DataFrame({"id": [1, 1], "t": [0, 1], "x": [-1, 1], "y": [0, 0], "z": [0, 0]})
    with pytest.raises(ValueError, match="exactly one"):
        particle_plane_crossings(
            frame, "id", "t", "x", "y", "z",
            plane_point=(0, 0, 0), plane_normal=(1, 0, 0),
        )



def test_segregation_profile_handles_constant_positions():
    frame = pd.DataFrame({"x": np.ones(10), "d": np.linspace(0.001, 0.002, 10)})
    profile, metrics = segregation_profile(frame, "x", "d", bins=10)
    assert len(profile) == 1
    assert metrics["populated_bins"] == 1



def test_segregation_index_uses_weighted_global_mean():
    frame = pd.DataFrame({
        "position": [0.0, 0.1, 0.9, 1.0],
        "diameter": [1.0, 1.0, 3.0, 3.0],
        "mass": [100.0, 100.0, 1.0, 1.0],
    })
    profile, metrics = segregation_profile(
        frame, "position", "diameter", bins=2, weights_col="mass"
    )
    expected_global = (1.0 * 200.0 + 3.0 * 2.0) / 202.0
    assert metrics["global_mean_diameter"] == pytest.approx(expected_global)
    assert metrics["segregation_index_pct"] == pytest.approx(
        profile["mean_diameter"].std(ddof=0) / expected_global * 100.0
    )


def test_segregation_index_is_nan_when_all_weights_are_zero():
    frame = pd.DataFrame({
        "position": [0.0, 1.0],
        "diameter": [1.0, 2.0],
        "mass": [0.0, 0.0],
    })
    _, metrics = segregation_profile(
        frame, "position", "diameter", bins=2, weights_col="mass"
    )
    assert np.isnan(metrics["global_mean_diameter"])
    assert np.isnan(metrics["segregation_index_pct"])



def test_plane_point_uses_same_source_units_as_particle_coordinates():
    frame = pd.DataFrame({
        "id": [1, 1],
        "time": [0.0, 2.0],
        "x": [-10.0, 10.0],
        "y": [0.0, 0.0],
        "z": [0.0, 0.0],
    })
    events = particle_plane_crossings(
        frame, "id", "time", "x", "y", "z",
        plane_point=(5.0, 0.0, 0.0),
        plane_normal=(1.0, 0.0, 0.0),
        length_unit_to_m=1e-3,
        particle_mass_kg=0.1,
    )
    assert len(events) == 1
    assert events.iloc[0]["time_s"] == pytest.approx(1.5)
