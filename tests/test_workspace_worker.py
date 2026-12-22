from pathlib import Path

import pandas as pd

from rocky_advanced.ui.workspace_worker import WorkspaceLoadWorker


def run_worker(descriptors):
    result = []
    errors = []
    cancelled = []
    worker = WorkspaceLoadWorker(datasets=descriptors)
    worker.signals.finished.connect(result.append)
    worker.signals.failed.connect(errors.append)
    worker.signals.cancelled.connect(lambda: cancelled.append(True))
    worker.run()
    return result, errors, cancelled


def test_workspace_worker_restores_file_dataset(tmp_path):
    source = tmp_path / "particles.csv"
    pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}).to_csv(source, index=False)
    descriptors = [{
        "name": "Particles",
        "source_kind": "file",
        "source_path": str(source),
        "source_key": "",
        "pipeline": {"steps": []},
    }]
    result, errors, cancelled = run_worker(descriptors)
    assert not errors
    assert not cancelled
    frame = result[0]["datasets"][0]["frame"]
    assert frame["x"].tolist() == [1.0, 2.0]


def test_workspace_worker_restores_demo_dataset():
    descriptors = [{
        "name": "Demo / Global histories",
        "source_kind": "demo",
        "source_path": "",
        "source_key": "Demo / Global histories",
        "pipeline": {"steps": []},
    }]
    result, errors, cancelled = run_worker(descriptors)
    assert not errors
    assert not cancelled
    frame = result[0]["datasets"][0]["frame"]
    assert {"time_s", "total_kinetic_energy_J"}.issubset(frame.columns)
    assert len(frame) == 301


def test_workspace_worker_restores_rocky_export_dataset(tmp_path):
    source = tmp_path / "rocky_export"
    source.mkdir()
    pd.DataFrame({"particle_id": [1], "x": [0.25]}).to_csv(
        source / "particles.csv", index=False
    )
    descriptors = [{
        "name": "particles",
        "source_kind": "rocky_export",
        "source_path": str(source),
        "source_key": "particles",
        "pipeline": {"steps": []},
    }]
    result, errors, cancelled = run_worker(descriptors)
    assert not errors
    assert not cancelled
    frame = result[0]["datasets"][0]["frame"]
    assert frame.iloc[0]["particle_id"] == 1
    assert frame.iloc[0]["x"] == 0.25


def test_workspace_worker_reports_missing_sources_without_touching_project(tmp_path):
    descriptors = [{
        "name": "Missing",
        "source_kind": "file",
        "source_path": str(tmp_path / "missing.csv"),
        "source_key": "",
        "pipeline": {"steps": []},
    }]
    result, errors, cancelled = run_worker(descriptors)
    assert not result
    assert errors
    assert "not found" in errors[0].lower()
    assert not cancelled
