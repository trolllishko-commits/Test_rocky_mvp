import numpy as np
import pandas as pd
import pytest

from rocky_advanced.core.particle_analysis import (
    derive_particle_kinematics,
    directional_transport_metrics,
    summarize_trajectories,
    vibration_spectrum_metrics,
)


def test_kinematics_uses_stable_particle_ids_and_si_units():
    frame = pd.DataFrame(
        {
            "id": [2, 1, 2, 1],
            "time": [1.0, 0.0, 0.0, 1.0],
            "x": [0.1, 0.0, 0.0, 0.1],
            "y": [0.0, 0.0, 0.0, 0.0],
            "z": [0.0, 0.0, 0.0, 0.0],
        }
    )
    result = derive_particle_kinematics(
        frame, "id", "time", "x", "y", "z",
        length_unit_to_m=1e-3, time_unit_to_s=1.0,
    )
    valid = result.loc[result["valid_velocity"]]
    assert len(valid) == 2
    assert np.allclose(valid["vx_m_s"], 1e-4)
    assert result.loc[~result["valid_velocity"], "speed_m_s"].isna().all()


def test_trajectory_summary_reports_path_and_net_displacement():
    frame = pd.DataFrame(
        {
            "id": [1, 1, 1],
            "time_s": [0.0, 1.0, 2.0],
            "x": [0.0, 1.0, 1.0],
            "y": [0.0, 0.0, 1.0],
            "z": [0.0, 0.0, 0.0],
        }
    )
    result = summarize_trajectories(frame, "id").iloc[0]
    assert result["path_length_m"] == pytest.approx(2.0)
    assert result["displacement_m"] == pytest.approx(np.sqrt(2.0))
    assert result["straightness"] == pytest.approx(np.sqrt(0.5))


def test_directional_metrics_project_velocity_on_screen_axes():
    frame = pd.DataFrame(
        {
            "vx_m_s": [1.0, 1.0, -1.0],
            "vy_m_s": [0.2, 0.0, 0.0],
            "vz_m_s": [0.0, 0.0, 0.0],
        }
    )
    result = directional_transport_metrics(frame)
    assert result["mean_transport_velocity_m_s"] == pytest.approx(1.0 / 3.0)
    assert result["mean_lateral_velocity_m_s"] == pytest.approx(0.2 / 3.0)
    assert result["forward_fraction_pct"] == pytest.approx(200.0 / 3.0)


def test_vibration_fft_recovers_frequency_amplitude_and_dynamic_coefficient():
    sample_rate = 1000.0
    time = np.arange(0.0, 2.0, 1.0 / sample_rate)
    amplitude = 0.002
    frequency = 10.0
    displacement = 0.01 + amplitude * np.sin(2.0 * np.pi * frequency * time)
    result = vibration_spectrum_metrics(time, displacement)
    assert result["dominant_frequency_hz"] == pytest.approx(frequency, abs=0.5)
    assert result["displacement_amplitude_m"] == pytest.approx(amplitude, rel=0.03)
    expected_k = amplitude * (2 * np.pi * frequency) ** 2 / 9.80665
    assert result["dynamic_coefficient"] == pytest.approx(expected_k, rel=0.03)


def test_vibration_analysis_rejects_nonuniform_sampling():
    time = np.array([0, 1, 2, 3, 4, 5, 6, 8], dtype=float)
    with pytest.raises(ValueError, match="uniform"):
        vibration_spectrum_metrics(time, np.sin(time))



def test_directional_metrics_reject_nonorthogonal_transport_axes():
    frame = pd.DataFrame({
        "vx_m_s": [1.0, 0.0],
        "vy_m_s": [0.0, 1.0],
        "vz_m_s": [0.0, 0.0],
    })
    with pytest.raises(ValueError, match="orthogonal"):
        directional_transport_metrics(
            frame, transport_axis=(1, 0, 0), lateral_axis=(1, 1, 0)
        )



@pytest.mark.parametrize("factor", [0.0, -1.0, float("nan"), float("inf")])
def test_kinematics_rejects_nonfinite_or_nonpositive_unit_factors(factor):
    frame = pd.DataFrame({
        "id": [1, 1],
        "time": [0.0, 1.0],
        "x": [0.0, 1.0],
        "y": [0.0, 0.0],
        "z": [0.0, 0.0],
    })
    with pytest.raises(ValueError, match="finite and positive"):
        derive_particle_kinematics(
            frame, "id", "time", "x", "y", "z",
            length_unit_to_m=factor,
        )


def test_vibration_metrics_rejects_invalid_gravity_and_tolerance():
    time = np.linspace(0.0, 1.0, 100)
    displacement = np.sin(2 * np.pi * 5 * time)
    with pytest.raises(ValueError, match="gravity_m_s2"):
        vibration_spectrum_metrics(time, displacement, gravity_m_s2=0.0)
    with pytest.raises(ValueError, match="uniformity_tolerance"):
        vibration_spectrum_metrics(time, displacement, uniformity_tolerance=-0.1)
