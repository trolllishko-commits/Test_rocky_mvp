import numpy as np
import pandas as pd
import pytest

from rocky_advanced.core.time_series import analyze_time_series


def test_fft_recovers_sine_frequency_and_amplitude():
    sample_rate = 1000.0
    time = np.arange(0.0, 2.0, 1.0 / sample_rate)
    signal = 2.5 * np.sin(2.0 * np.pi * 12.0 * time)
    time_series, spectrum, summary = analyze_time_series(
        time, signal, window="hann", detrend_mean=True
    )
    assert len(time_series) == len(time)
    assert summary["spectrum_available"] is True
    assert summary["dominant_frequency"] == pytest.approx(12.0, abs=0.5)
    assert summary["dominant_amplitude"] == pytest.approx(2.5, rel=0.03)
    assert summary["rms"] == pytest.approx(2.5 / np.sqrt(2), rel=0.01)
    assert spectrum["frequency"].iloc[1] == pytest.approx(0.5)


def test_nonuniform_sampling_keeps_time_statistics_but_disables_fft():
    time = np.array([0.0, 1.0, 2.0, 3.0, 4.2, 5.0])
    signal = np.array([1.0, 2.0, 1.0, 0.0, -1.0, 0.0])
    time_series, spectrum, summary = analyze_time_series(time, signal)
    assert len(time_series) == len(signal)
    assert spectrum.empty
    assert summary["spectrum_available"] is False
    assert summary["uniform_sampling"] is False
    assert "Неравномерная" in summary["spectrum_note"]


def test_unsorted_samples_are_sorted_before_analysis():
    time = [2.0, 0.0, 1.0, 3.0]
    values = [20.0, 0.0, 10.0, 30.0]
    time_series, _, summary = analyze_time_series(time, values)
    assert time_series["time"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert time_series["value"].tolist() == [0.0, 10.0, 20.0, 30.0]
    assert summary["mean"] == pytest.approx(15.0)


def test_nonfinite_pairs_are_excluded_and_reported():
    time = [0.0, 1.0, np.nan, 3.0, 4.0, 5.0]
    values = [0.0, 1.0, 99.0, np.inf, 0.0, -1.0]
    time_series, _, summary = analyze_time_series(time, values)
    assert len(time_series) == 4
    assert summary["excluded_rows"] == 2
    assert summary["sample_count"] == 4


def test_duplicate_time_values_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        analyze_time_series([0.0, 1.0, 1.0, 2.0], [1.0, 2.0, 3.0, 4.0])


def test_insufficient_samples_report_statistics_without_fft():
    _, spectrum, summary = analyze_time_series([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    assert spectrum.empty
    assert summary["spectrum_available"] is False
    assert "не менее четырёх" in summary["spectrum_note"]


@pytest.mark.parametrize("window", ["rectangular", "hann", "hamming"])
def test_all_supported_windows_produce_a_spectrum(window):
    time = np.arange(64, dtype=float) * 0.1
    values = np.sin(2 * np.pi * 0.625 * time)
    _, spectrum, summary = analyze_time_series(time, values, window=window)
    assert summary["spectrum_available"] is True
    assert not spectrum.empty


def test_invalid_window_and_time_length_are_rejected():
    with pytest.raises(ValueError, match="window"):
        analyze_time_series([0, 1, 2, 3], [0, 1, 0, -1], window="blackman")
    with pytest.raises(ValueError, match="equal length"):
        analyze_time_series([0, 1], [1])
