import json

import pytest

from rocky_advanced.core.workspace_session import (
    load_workspace_session,
    save_workspace_session,
    validate_workspace_session,
)


def valid_session(tmp_path):
    source = tmp_path / "particles.csv"
    source.write_text("x,y,z\n0,0,0\n", encoding="utf-8")
    return {
        "application": "Rocky DEM Advanced",
        "schema_version": 1,
        "datasets": [{
            "name": "Particles",
            "source_kind": "file",
            "source_path": str(source),
            "source_key": "",
            "source": str(source),
            "pipeline": {"steps": []},
        }],
        "active_dataset": "Particles",
        "active_time_field": "time_s",
        "time_index": 4,
        "workspace_tab": 1,
        "geometry": "YWJj",
        "window_state": "ZGVm",
    }


def test_validate_workspace_session_keeps_saved_settings(tmp_path):
    result = validate_workspace_session(valid_session(tmp_path))
    assert result["active_dataset"] == "Particles"
    assert result["active_time_field"] == "time_s"
    assert result["time_index"] == 4
    assert result["workspace_tab"] == 1


def test_workspace_session_json_roundtrip(tmp_path):
    source = tmp_path / "particles.csv"
    source.write_text("x,y,z\n0,0,0\n", encoding="utf-8")
    session = valid_session(tmp_path)
    path = tmp_path / "analysis.rws"
    save_workspace_session(session, path)
    restored = load_workspace_session(path)
    assert restored["datasets"][0]["source_path"] == str(source)
    assert restored["active_dataset"] == "Particles"


def test_workspace_session_rejects_duplicate_names(tmp_path):
    session = valid_session(tmp_path)
    session["datasets"].append(dict(session["datasets"][0]))
    with pytest.raises(ValueError, match="Duplicate dataset name"):
        validate_workspace_session(session)


@pytest.mark.parametrize("kind,path,key,reason", [
    ("file", "relative.csv", "", "absolute file path"),
    ("rocky_export", "", "Particles", "no source path"),
    ("network", "/tmp/data", "", "Unsupported source kind"),
])
def test_workspace_session_rejects_invalid_sources(tmp_path, kind, path, key, reason):
    session = valid_session(tmp_path)
    session["datasets"][0]["source_kind"] = kind
    session["datasets"][0]["source_path"] = path
    session["datasets"][0]["source_key"] = key
    with pytest.raises(ValueError, match=reason):
        validate_workspace_session(session)


def test_workspace_session_falls_back_to_first_dataset_if_active_is_missing(tmp_path):
    session = valid_session(tmp_path)
    session["active_dataset"] = "Not in session"
    assert validate_workspace_session(session)["active_dataset"] == "Particles"


def test_workspace_session_rejects_unsupported_schema(tmp_path):
    session = valid_session(tmp_path)
    session["schema_version"] = 999
    with pytest.raises(ValueError, match="Unsupported workspace session version"):
        validate_workspace_session(session)



def test_workspace_session_rejects_rocky_export_without_dataset_key(tmp_path):
    session = valid_session(tmp_path)
    session["datasets"][0]["source_kind"] = "rocky_export"
    session["datasets"][0]["source_path"] = str(tmp_path / "export")
    session["datasets"][0]["source_key"] = ""
    with pytest.raises(ValueError, match="no Rocky export dataset key"):
        validate_workspace_session(session)



def test_workspace_session_accepts_stl_mesh_source(tmp_path):
    source = tmp_path / "geometry.stl"
    source.write_text("solid empty\nendsolid empty\n", encoding="utf-8")
    session = valid_session(tmp_path)
    session["datasets"][0]["source_kind"] = "stl_mesh"
    session["datasets"][0]["source_path"] = str(source)
    result = validate_workspace_session(session)
    assert result["datasets"][0]["source_kind"] == "stl_mesh"
    assert result["datasets"][0]["source_path"] == str(source)
