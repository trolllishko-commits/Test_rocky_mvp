from threading import Event

import pandas as pd
import pytest

from rocky_advanced.core.io import ImportCancelled, load_export_folder, read_table


def test_csv_reader_accumulates_chunks_and_reports_progress(tmp_path):
    path = tmp_path / "large.csv"
    pd.DataFrame({"time": range(11), "value": range(11, 22)}).to_csv(path, index=False)
    messages = []
    result = read_table(path, chunksize=3, progress_callback=messages.append)
    assert len(result) == 11
    assert result["value"].tolist() == list(range(11, 22))
    assert len(messages) >= 4
    assert "11" in messages[-1]


def test_csv_reader_can_be_cancelled_between_chunks(tmp_path):
    path = tmp_path / "large.csv"
    pd.DataFrame({"value": range(20)}).to_csv(path, index=False)
    cancel = Event()

    def cancel_after_first_chunk(message):
        cancel.set()

    with pytest.raises(ImportCancelled):
        read_table(
            path,
            chunksize=3,
            cancel_event=cancel,
            progress_callback=cancel_after_first_chunk,
        )


def test_folder_import_recurses_and_keeps_manifest(tmp_path):
    (tmp_path / "particles").mkdir()
    pd.DataFrame({"x": [1, 2]}).to_csv(tmp_path / "particles" / "snapshots.csv", index=False)
    (tmp_path / "manifest.json").write_text(
        '{"application":"Ansys Rocky DEM","warnings":[]}', encoding="utf-8"
    )
    tables, manifest = load_export_folder(tmp_path)
    assert list(tables) == ["particles/snapshots"]
    assert tables["particles/snapshots"]["x"].tolist() == [1, 2]
    assert manifest["application"] == "Ansys Rocky DEM"


def test_folder_import_can_be_cancelled_before_read(tmp_path):
    (tmp_path / "data.csv").write_text("value\n1\n", encoding="utf-8")
    cancel = Event()
    cancel.set()
    with pytest.raises(ImportCancelled):
        load_export_folder(tmp_path, cancel_event=cancel)
