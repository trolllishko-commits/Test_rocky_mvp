"""Portable project manifest and provenance helpers."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import json
from typing import Any

PROJECT_SCHEMA_VERSION=1

def create_project_manifest(name: str, description: str = "") -> dict[str, Any]:
    if not name.strip(): raise ValueError("Project name cannot be empty")
    return {"schema_version":PROJECT_SCHEMA_VERSION,"application":"Rocky DEM Advanced",
            "project_name":name,"description":description,
            "created_at":datetime.now(timezone.utc).isoformat(),
            "datasets":[],"analyses":[]}

def save_project_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    p=Path(path)
    if p.suffix.lower()!=".json": raise ValueError("Project manifest must use .json")
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    return p

def load_project_manifest(path: str | Path) -> dict[str, Any]:
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("application")!="Rocky DEM Advanced": raise ValueError("Not a Rocky DEM Advanced project")
    if data.get("schema_version")!=PROJECT_SCHEMA_VERSION: raise ValueError("Unsupported project schema version")
    return data
