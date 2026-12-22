"""Generic time-series statistics and frequency analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd


VALID_WINDOWS = {"rectangular", "hann", "hamming"}


def analyze_time_series(
    time,
    values,
    *,
    window: str = "hann",
    detrend_mean: bool = True,
    uniformity_tolerance_pct: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int | bool | str | None]]:
    """Analyze one scalar signal without assuming its physical meaning or units.

    The inputs are sorted by time. Non-finite pairs are excluded. Time-domain
    statistics are always calculated when at least two valid samples remain.
    FFT is returned only for sufficiently long, uniquely timestamped and
    approximately uniformly sampled signals. Frequency is expressed as
    inverse units of the supplied time field; no unit conversion is assumed.
    """
    if window not in VALID_WINDOWS:
        raise ValueError(f"window must be one of {sorted(VALID_WINDOWS)}")
    if not np.isfinite(uniformity_tolerance_pct) or uniformity_tolerance_pct < 0:
        raise ValueError("uniformity_tolerance_pct must be finite and non-negative")

    t = pd.to_numeric(pd.Series(time), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y):
        raise ValueError("time and values must be one-dimensional arrays of equal length")

    finite = np.isfinite(t) & np.isfinite(y)
    excluded = int(len(t) - int(finite.sum()))
    t = t[finite]
    y = y[finite]
    if len(t) < 2:
        raise ValueError("At least two finite time/value pairs are required")

    order = np.argsort(t, kind="mergesort")
    t = t[order]
    y = y[order]
    delta = np.diff(t)
    if np.any(delta <= 0):
        raise ValueError("Time values must be unique; filter to one signal/group before analysis")

    dt = float(np.median(delta))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Time step must be positive and finite")
    jitter_pct = float(np.max(np.abs(delta - dt)) / dt * 100.0)
    uniform = jitter_pct <= float(uniformity_tolerance_pct)
    signal_mean = float(np.mean(y))
    std = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak_to_peak = float(np.max(y) - np.min(y))
    duration = float(t[-1] - t[0])

    time_series = pd.DataFrame({"time": t, "value": y})
    summary: dict[str, float | int | bool | str | None] = {
        "sample_count": int(len(y)),
        "excluded_rows": excluded,
        "duration": duration,
        "median_time_step": dt,
        "sampling_jitter_pct": jitter_pct,
        "uniform_sampling": bool(uniform),
        "minimum": float(np.min(y)),
        "maximum": float(np.max(y)),
        "mean": signal_mean,
        "median": float(np.median(y)),
        "standard_deviation": std,
        "rms": rms,
        "peak_to_peak": peak_to_peak,
        "window": window,
        "detrended": bool(detrend_mean),
        "spectrum_available": False,
        "dominant_frequency": None,
        "dominant_amplitude": None,
        "spectrum_note": "",
    }

    empty_spectrum = pd.DataFrame(columns=["frequency", "amplitude"])
    if not uniform:
        summary["spectrum_note"] = (
            "Неравномерная временная дискретизация: FFT не рассчитан. "
            "Измените допуск или выберите равномерный интервал."
        )
        return time_series, empty_spectrum, summary

    if len(y) < 4:
        summary["spectrum_note"] = "Для спектрального анализа требуется не менее четырёх отсчётов."
        return time_series, empty_spectrum, summary

    signal = y - signal_mean if detrend_mean else y.copy()
    if window == "hann":
        window_values = np.hanning(len(signal))
    elif window == "hamming":
        window_values = np.hamming(len(signal))
    else:
        window_values = np.ones(len(signal), dtype=float)

    coherent_gain = float(window_values.sum())
    if coherent_gain <= np.finfo(float).eps:
        summary["spectrum_note"] = "Недостаточный коэффициент усиления выбранного окна."
        return time_series, empty_spectrum, summary

    transformed = np.fft.rfft(signal * window_values)
    amplitude = np.abs(transformed) / coherent_gain
    if len(amplitude) > 1:
        if len(signal) % 2 == 0:
            amplitude[1:-1] *= 2.0
        else:
            amplitude[1:] *= 2.0
    frequencies = np.fft.rfftfreq(len(signal), d=dt)
    spectrum = pd.DataFrame({
        "frequency": frequencies,
        "amplitude": amplitude,
    })

    positive = frequencies > 0
    if positive.any():
        dominant_index = int(np.argmax(amplitude[positive]))
        positive_indices = np.flatnonzero(positive)
        peak_index = int(positive_indices[dominant_index])
        summary["dominant_frequency"] = float(frequencies[peak_index])
        summary["dominant_amplitude"] = float(amplitude[peak_index])
    else:
        summary["dominant_frequency"] = 0.0
        summary["dominant_amplitude"] = float(amplitude[0]) if len(amplitude) else None

    summary["spectrum_available"] = True
    summary["spectrum_note"] = "Односторонний амплитудный спектр."
    return time_series, spectrum, summary
