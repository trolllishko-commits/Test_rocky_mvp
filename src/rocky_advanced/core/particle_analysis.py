"""Particle kinematics and vibration analysis for Rocky DEM exports.

Coordinate columns are interpreted in the selected length unit and time values
in the selected time unit. No particle trajectories are inferred unless a
stable particle identifier is present in the input table.
"""
from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import pandas as pd

GRAVITY_M_S2 = 9.80665


def _numeric(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)


def derive_particle_kinematics(
    frame: pd.DataFrame,
    particle_id_col: str,
    time_col: str,
    x_col: str,
    y_col: str,
    z_col: str,
    *,
    length_unit_to_m: float = 1.0,
    time_unit_to_s: float = 1.0,
) -> pd.DataFrame:
    """Derive finite-difference particle velocities from identified snapshots.

    Velocity is assigned to the later sample of each pair. The first sample
    for each particle has NaN velocity. Rows with duplicate particle/time
    pairs are reduced to the last row before differencing.
    """
    required = [particle_id_col, time_col, x_col, y_col, z_col]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise KeyError("Missing required columns: " + ", ".join(missing))
    if (
        not np.isfinite(length_unit_to_m)
        or not np.isfinite(time_unit_to_s)
        or length_unit_to_m <= 0
        or time_unit_to_s <= 0
    ):
        raise ValueError("Unit conversion factors must be finite and positive")

    out = frame.copy()
    out["_time_s"] = _numeric(out[time_col]) * float(time_unit_to_s)
    out["_x_m"] = _numeric(out[x_col]) * float(length_unit_to_m)
    out["_y_m"] = _numeric(out[y_col]) * float(length_unit_to_m)
    out["_z_m"] = _numeric(out[z_col]) * float(length_unit_to_m)
    out = out.loc[
        out[particle_id_col].notna()
        & np.isfinite(out["_time_s"])
        & np.isfinite(out["_x_m"])
        & np.isfinite(out["_y_m"])
        & np.isfinite(out["_z_m"])
    ].copy()
    if out.empty:
        raise ValueError("No rows have a particle ID, time and three finite coordinates")

    out = out.sort_values([particle_id_col, "_time_s"], kind="mergesort")
    out = out.drop_duplicates([particle_id_col, "_time_s"], keep="last")
    grouped = out.groupby(particle_id_col, sort=False, dropna=False)

    out["dt_s"] = grouped["_time_s"].diff()
    out["vx_m_s"] = grouped["_x_m"].diff() / out["dt_s"]
    out["vy_m_s"] = grouped["_y_m"].diff() / out["dt_s"]
    out["vz_m_s"] = grouped["_z_m"].diff() / out["dt_s"]
    valid = np.isfinite(out["dt_s"]) & (out["dt_s"] > 0)
    for col in ("vx_m_s", "vy_m_s", "vz_m_s"):
        out.loc[~valid, col] = np.nan

    out["speed_m_s"] = np.sqrt(
        out["vx_m_s"] ** 2 + out["vy_m_s"] ** 2 + out["vz_m_s"] ** 2
    )
    out["horizontal_speed_m_s"] = np.hypot(out["vx_m_s"], out["vy_m_s"])
    out["valid_velocity"] = valid
    out = out.drop(columns=["_time_s", "_x_m", "_y_m", "_z_m"])
    return out.reset_index(drop=True)


def summarize_trajectories(
    kinematics: pd.DataFrame,
    particle_id_col: str,
    time_col: str = "time_s",
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    *,
    length_unit_to_m: float = 1.0,
    time_unit_to_s: float = 1.0,
) -> pd.DataFrame:
    """Summarize path length, displacement and mean velocity for each particle."""
    if (
        not np.isfinite(length_unit_to_m)
        or not np.isfinite(time_unit_to_s)
        or length_unit_to_m <= 0
        or time_unit_to_s <= 0
    ):
        raise ValueError("Unit conversion factors must be finite and positive")
    required = [particle_id_col, time_col, x_col, y_col, z_col]
    missing = [name for name in required if name not in kinematics.columns]
    if missing:
        raise KeyError("Missing required columns: " + ", ".join(missing))

    data = kinematics.copy()
    for col in (time_col, x_col, y_col, z_col):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=required)
    rows: list[dict] = []

    for particle_id, group in data.groupby(particle_id_col, sort=False):
        group = group.sort_values(time_col, kind="mergesort")
        points = group[[x_col, y_col, z_col]].to_numpy(dtype=float) * length_unit_to_m
        times = group[time_col].to_numpy(dtype=float) * time_unit_to_s
        if len(points) < 2:
            continue
        dt = np.diff(times)
        valid = np.isfinite(dt) & (dt > 0)
        if not valid.any():
            continue
        displacement_vector = points[-1] - points[0]
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        path_length = float(segment_lengths[valid].sum())
        duration = float(times[-1] - times[0])
        displacement = float(np.linalg.norm(displacement_vector))
        row = {
            particle_id_col: particle_id,
            "samples": int(len(group)),
            "duration_s": duration,
            "path_length_m": path_length,
            "displacement_m": displacement,
            "straightness": displacement / path_length if path_length > 0 else np.nan,
            "mean_net_vx_m_s": displacement_vector[0] / duration if duration > 0 else np.nan,
            "mean_net_vy_m_s": displacement_vector[1] / duration if duration > 0 else np.nan,
            "mean_net_vz_m_s": displacement_vector[2] / duration if duration > 0 else np.nan,
            "path_mean_speed_m_s": path_length / duration if duration > 0 else np.nan,
        }
        if "speed_m_s" in group.columns:
            speed = pd.to_numeric(group["speed_m_s"], errors="coerce").dropna()
            row["max_speed_m_s"] = float(speed.max()) if len(speed) else np.nan
            row["sample_mean_speed_m_s"] = float(speed.mean()) if len(speed) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def directional_transport_metrics(
    kinematics: pd.DataFrame,
    transport_axis: Sequence[float] = (1.0, 0.0, 0.0),
    lateral_axis: Sequence[float] = (0.0, 1.0, 0.0),
) -> dict[str, float | int]:
    """Project particle velocities onto normalized transport and lateral axes."""
    required = ["vx_m_s", "vy_m_s", "vz_m_s"]
    missing = [name for name in required if name not in kinematics.columns]
    if missing:
        raise KeyError("Velocity columns are missing; derive kinematics first")

    def unit(vector: Sequence[float], name: str) -> np.ndarray:
        value = np.asarray(vector, dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError(name + " must contain three finite components")
        norm = float(np.linalg.norm(value))
        if norm == 0:
            raise ValueError(name + " cannot be a zero vector")
        return value / norm

    axis = unit(transport_axis, "transport_axis")
    lateral = unit(lateral_axis, "lateral_axis")
    if abs(float(np.dot(axis, lateral))) > 1e-6:
        raise ValueError("lateral_axis must be orthogonal to transport_axis")
    velocity = kinematics[required].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    velocity = velocity[np.isfinite(velocity).all(axis=1)]
    if not len(velocity):
        raise ValueError("No valid velocity samples are available")

    v_transport = velocity @ axis
    v_lateral = velocity @ lateral
    speed = np.linalg.norm(velocity, axis=1)
    return {
        "samples": int(len(velocity)),
        "mean_transport_velocity_m_s": float(v_transport.mean()),
        "median_transport_velocity_m_s": float(np.median(v_transport)),
        "mean_lateral_velocity_m_s": float(v_lateral.mean()),
        "mean_speed_m_s": float(speed.mean()),
        "rms_speed_m_s": float(np.sqrt(np.mean(speed ** 2))),
        "forward_fraction_pct": float(np.mean(v_transport > 0) * 100.0),
        "backward_fraction_pct": float(np.mean(v_transport < 0) * 100.0),
    }


def vibration_spectrum_metrics(
    time_values: Sequence[float],
    displacement_values: Sequence[float],
    *,
    length_unit_to_m: float = 1.0,
    time_unit_to_s: float = 1.0,
    gravity_m_s2: float = GRAVITY_M_S2,
    uniformity_tolerance: float = 0.02,
) -> dict[str, float | int]:
    """Estimate dominant frequency and fundamental displacement amplitude by FFT.

    The signal is assumed to be a uniformly sampled displacement history.
    Amplitude is the peak amplitude of the dominant FFT component (not peak-to-
    peak amplitude). The dimensionless dynamic coefficient is A*(2*pi*f)^2/g.
    """
    if (
        not np.isfinite(length_unit_to_m)
        or not np.isfinite(time_unit_to_s)
        or length_unit_to_m <= 0
        or time_unit_to_s <= 0
    ):
        raise ValueError("Unit conversion factors must be finite and positive")
    if not np.isfinite(gravity_m_s2) or gravity_m_s2 <= 0:
        raise ValueError("gravity_m_s2 must be finite and positive")
    if not np.isfinite(uniformity_tolerance) or uniformity_tolerance < 0:
        raise ValueError("uniformity_tolerance must be finite and non-negative")
    t = np.asarray(time_values, dtype=float) * float(time_unit_to_s)
    x = np.asarray(displacement_values, dtype=float) * float(length_unit_to_m)
    if t.ndim != 1 or x.ndim != 1 or len(t) != len(x):
        raise ValueError("Time and displacement must be one-dimensional arrays of equal length")
    mask = np.isfinite(t) & np.isfinite(x)
    t, x = t[mask], x[mask]
    if len(t) < 8:
        raise ValueError("At least 8 valid samples are required for frequency analysis")
    order = np.argsort(t)
    t, x = t[order], x[order]
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("Time values must be strictly increasing without duplicates")
    sample_dt = float(np.median(dt))
    if sample_dt <= 0:
        raise ValueError("Invalid sampling interval")
    jitter = float(np.max(np.abs(dt - sample_dt)) / sample_dt)
    if jitter > uniformity_tolerance:
        raise ValueError(
            f"Sampling is not sufficiently uniform (relative interval variation {jitter:.3%})"
        )

    signal = x - float(np.mean(x))
    window = np.hanning(len(signal))
    spectrum = np.fft.rfft(signal * window)
    frequencies = np.fft.rfftfreq(len(signal), d=sample_dt)
    if len(frequencies) < 2:
        raise ValueError("Insufficient frequency resolution")
    amplitudes = 2.0 * np.abs(spectrum) / max(float(window.sum()), np.finfo(float).eps)
    amplitudes[0] = 0.0
    peak_index = int(np.argmax(amplitudes))
    dominant_frequency = float(frequencies[peak_index])
    amplitude = float(amplitudes[peak_index])
    peak_acceleration = amplitude * (2.0 * np.pi * dominant_frequency) ** 2
    return {
        "samples": int(len(signal)),
        "sampling_frequency_hz": 1.0 / sample_dt,
        "frequency_resolution_hz": float(1.0 / (len(signal) * sample_dt)),
        "dominant_frequency_hz": dominant_frequency,
        "displacement_amplitude_m": amplitude,
        "displacement_rms_m": float(np.sqrt(np.mean(signal ** 2))),
        "peak_acceleration_m_s2": float(peak_acceleration),
        "dynamic_coefficient": float(peak_acceleration / gravity_m_s2),
        "sampling_jitter_pct": jitter * 100.0,
    }
