import pandas as pd
import pytest

from rocky_advanced.core.export_presets import ExportPreset, export_with_preset


def sample_frame():
    return pd.DataFrame({
        "time_s": [0.0, 0.5, 1.0, 1.5],
        "particle_id": [1, 1, 1, 2],
        "x": [0.0, 0.1, 0.2, 0.3],
        "material": ["A", "A", "B", "B"],
    })


def test_preset_selects_columns_and_time_range():
    preset = ExportPreset(
        name="Window",
        columns=["particle_id", "x"],
        time_column="time_s",
        time_start=0.5,
        time_end=1.0,
    )
    result = preset.apply(sample_frame())
    assert result.columns.tolist() == ["particle_id", "x"]
    assert result["particle_id"].tolist() == [1, 1]
    assert result["x"].tolist() == pytest.approx([0.1, 0.2])


def test_preset_without_columns_exports_all_columns():
    result = ExportPreset().apply(sample_frame())
    assert result.equals(sample_frame())


def test_preset_rejects_missing_field():
    with pytest.raises(KeyError, match="missing columns"):
        ExportPreset(columns=["not_here"]).apply(sample_frame())


def test_preset_rejects_invalid_time_range():
    with pytest.raises(ValueError, match="greater than"):
        ExportPreset(time_column="time_s", time_start=2, time_end=1).apply(sample_frame())


def test_preset_json_roundtrip(tmp_path):
    path = tmp_path / "export.json"
    original = ExportPreset("Coordinates", ["x", "y"], "time_s", 0.0, 2.0)
    original.save(path)
    restored = ExportPreset.load(path)
    assert restored == original


def test_export_preset_writes_csv(tmp_path):
    path = tmp_path / "selected.csv"
    preset = ExportPreset(columns=["particle_id", "x"], time_column="time_s", time_start=0.5)
    export_with_preset(sample_frame(), path, preset)
    result = pd.read_csv(path)
    assert result.columns.tolist() == ["particle_id", "x"]
    assert len(result) == 3


def test_export_preset_rejects_unknown_file_type(tmp_path):
    with pytest.raises(ValueError, match="Unsupported export format"):
        export_with_preset(sample_frame(), tmp_path / "selected.txt", ExportPreset())
