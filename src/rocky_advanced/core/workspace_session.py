"""Versioned JSON workspace session manifests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

APPLICATION_ID = "Rocky DEM Advanced"
SESSION_SCHEMA_VERSION = 1
SUPPORTED_SOURCE_KINDS = {"file", "rocky_export", "demo", "stl_mesh"}


def validate_workspace_session(data: Any) -> dict[str, Any]:
    """Validate session metadata without opening the referenced source files."""
    if not isinstance(data, dict):
        raise ValueError("Workspace session must be a JSON object")
    if data.get("application") != APPLICATION_ID:
        raise ValueError("This file is not a Rocky DEM Advanced workspace session")
    if data.get("schema_version") != SESSION_SCHEMA_VERSION:
        raise ValueError("Unsupported workspace session version")
    datasets = data.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("Workspace session does not contain any datasets")

    seen_names: set[str] = set()
    normalized = []
    for index, item in enumerate(datasets):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset entry {index + 1} must be an object")
        name = str(item.get("name", "")).strip()
        kind = str(item.get("source_kind", ""))
        if not name:
            raise ValueError(f"Dataset entry {index + 1} has no name")
        if name in seen_names:
            raise ValueError(f"Duplicate dataset name in session: {name}")
        if kind not in SUPPORTED_SOURCE_KINDS:
            raise ValueError(f"Unsupported source kind '{kind}' for dataset '{name}'")
        source_path = str(item.get("source_path", "") or "")
        source_key = str(item.get("source_key", "") or "")
        if kind in {"file", "rocky_export", "stl_mesh"} and not source_path:
            raise ValueError(f"Dataset '{name}' has no source path")
        if kind in {"file", "stl_mesh"} and not Path(source_path).is_absolute():
            raise ValueError(f"Dataset '{name}' must use an absolute file path")
        if kind == "rocky_export" and not Path(source_path).is_absolute():
            raise ValueError(f"Dataset '{name}' must use an absolute Rocky export folder path")
        if kind == "rocky_export" and not source_key:
            raise ValueError(f"Dataset '{name}' has no Rocky export dataset key")

        pipeline = item.get("pipeline", {"steps": []})
        if not isinstance(pipeline, dict) or not isinstance(pipeline.get("steps", []), list):
            raise ValueError(f"Invalid Pipeline data for dataset '{name}'")
        normalized.append({
            "name": name,
            "source_kind": kind,
            "source_path": source_path,
            "source_key": source_key,
            "source": str(item.get("source", source_path) or ""),
            "run_id": str(item.get("run_id", "") or ""),
            "run_title": str(item.get("run_title", "") or ""),
            "entity": str(item.get("entity", "Study") or "Study"),
            "data_kind": str(item.get("data_kind", "table") or "table"),
            "source_file": str(item.get("source_file", "") or ""),
            "manifest_name": str(item.get("manifest_name", "") or ""),
            "time_step_index": item.get("time_step_index"),
            "pipeline": pipeline,
        })
        seen_names.add(name)

    active_dataset = data.get("active_dataset")
    if active_dataset not in seen_names:
        active_dataset = normalized[0]["name"]

    active_time_field = data.get("active_time_field")
    if active_time_field is not None and not isinstance(active_time_field, str):
        raise ValueError("active_time_field must be a string or null")

    workspace_tab = data.get("workspace_tab", 0)
    if not isinstance(workspace_tab, int) or isinstance(workspace_tab, bool) or workspace_tab < 0:
        workspace_tab = 0

    geometry = data.get("geometry", "")
    state = data.get("window_state", "")
    if not isinstance(geometry, str) or not isinstance(state, str):
        raise ValueError("Window layout fields must be base64 strings")

    return {
        "application": APPLICATION_ID,
        "schema_version": SESSION_SCHEMA_VERSION,
        "datasets": normalized,
        "active_dataset": active_dataset,
        "active_time_field": active_time_field,
        "time_index": max(0, int(data.get("time_index", 0) or 0)),
        "workspace_tab": workspace_tab,
        "geometry": geometry,
        "window_state": state,
    }


def save_workspace_session(data: dict[str, Any], path: str | Path) -> Path:
    """Validate and write a human-readable workspace manifest."""
    session = validate_workspace_session(data)
    target = Path(path)
    if target.suffix.lower() not in {".json", ".rws"}:
        raise ValueError("Workspace session extension must be .json or .rws")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(session, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def load_workspace_session(path: str | Path) -> dict[str, Any]:
    """Read and validate a workspace session manifest."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_workspace_session(data)
