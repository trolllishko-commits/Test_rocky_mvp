"""Run/entity metadata and safe alignment helpers for Rocky exports."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def _normal_path(value: str) -> str:
    return str(value).replace("\\", "/").lstrip("./").lower()


def _infer_export_entry(dataset_key: str) -> dict[str, Any]:
    key = _normal_path(dataset_key)
    leaf = key.rsplit("/", 1)[-1]
    if key.startswith("particles/") or leaf.startswith("particles_curve_"):
        if "snapshot" in leaf:
            return {"entity": "Particles", "kind": "particle_snapshots"}
        if "curve" in leaf:
            return {"entity": "Particles", "kind": "curve"}
        return {"entity": "Particles", "kind": "grid_function_array"}
    if key.startswith("contacts/") or leaf.startswith("contactdata_curve_"):
        if "curve" in leaf:
            return {"entity": "ContactData", "kind": "curve"}
        if "contact_properties" in leaf:
            return {"entity": "ContactData", "kind": "contact_grid_functions"}
        return {"entity": "ContactData", "kind": "contact_grid_function"}
    if "curve" in leaf:
        entity = "ContactData" if "contact" in leaf else "Particles" if "particle" in leaf else "Study"
        return {"entity": entity, "kind": "curve"}
    return {"entity": "Study", "kind": "table"}


def describe_rocky_export_tables(tables: dict[str, pd.DataFrame], manifest: dict, root: str | Path) -> list[dict[str, Any]]:
    root_path = Path(root)
    manifest_entries = {
        _normal_path(entry["file"]): dict(entry)
        for entry in manifest.get("files", []) if entry.get("file")
    }
    datasets: list[dict[str, Any]] = []
    for key, original_frame in tables.items():
        metadata = manifest_entries.get(_normal_path(f"{key}.csv")) or _infer_export_entry(key)
        frame = original_frame
        step = metadata.get("time_step_index")
        if step is not None and "_time_step_index" not in frame.columns:
            frame = frame.copy()
            frame["_time_step_index"] = int(step)
        inferred = _infer_export_entry(key)
        datasets.append({
            "name": str(key), "frame": frame, "source": str(root_path / key),
            "source_kind": "rocky_export", "source_path": str(root_path),
            "source_key": str(key), "run_id": str(root_path.resolve()),
            "run_title": root_path.name or "Расчёт Rocky",
            "entity": str(metadata.get("entity") or inferred["entity"]),
            "data_kind": str(metadata.get("kind") or inferred["kind"]),
            "source_file": str(metadata.get("file") or f"{key}.csv"),
            "manifest_name": str(metadata.get("name") or ""),
            "time_step_index": int(step) if step is not None else None,
        })
    return datasets


def entity_display_name(entity: str) -> str:
    return {
        "Particles": "Частицы", "ContactData": "Контакты",
        "Geometry": "Геометрия", "Study": "Расчёт",
        "Materials": "Материалы", "Boundaries": "Границы",
    }.get(entity, entity)


def dataset_display_name(name: str, descriptor: dict[str, Any]) -> str:
    entity = entity_display_name(str(descriptor.get("entity") or "Study"))
    kind = str(descriptor.get("data_kind") or "table")
    if kind == "particle_snapshots":
        return f"{entity} — временные снимки"
    if kind in {"contact_grid_functions", "contact_grid_function"}:
        return f"{entity} — контактные поля"
    if kind == "grid_function_array":
        return f"{entity} — массив свойств"
    if kind == "curve":
        label = descriptor.get("manifest_name") or Path(name).name.replace("_", " ")
        return f"{entity} — {label}"
    return f"{entity} — {Path(name).name}"


def combine_snapshot_datasets(datasets: list[tuple[str, pd.DataFrame]]) -> tuple[pd.DataFrame | None, list[str]]:
    """Stack compatible contact snapshots; array_index is never a cross-step key."""
    groups: dict[tuple[str, ...], list[pd.DataFrame]] = {}
    for _name, frame in datasets:
        if frame is not None:
            groups.setdefault(tuple(str(c) for c in frame.columns), []).append(frame)
    if not groups:
        return None, []
    _signature, selected = max(
        groups.items(), key=lambda item: (len(item[0]), sum(len(frame) for frame in item[1]))
    )
    warnings = []
    if len(groups) > 1:
        warnings.append(
            "Контактные массивы имеют разные схемы. Выбрана наиболее полная совместимая группа; "
            "array_index между массивами не связывается."
        )
    return pd.concat(selected, ignore_index=True, copy=False), warnings


def combine_curve_datasets(
    datasets: list[tuple[str, pd.DataFrame, dict[str, Any]]],
) -> tuple[pd.DataFrame, list[str]]:
    """Outer-align scalar histories by explicit physical time, never by row position."""
    result = pd.DataFrame()
    warnings: list[str] = []
    for dataset_name, frame, descriptor in datasets:
        if frame is None or frame.empty:
            continue
        lookup = {str(column).strip().lower(): str(column) for column in frame.columns}
        time_name = next(
            (lookup[key] for key in ("time", "time_s", "time (s)", "simulation time", "t") if key in lookup),
            None,
        )
        if time_name is None:
            warnings.append(f"{dataset_name}: кривая пропущена — отсутствует физическое время.")
            continue
        data = frame.copy()
        data["_shared_time"] = pd.to_numeric(data[time_name], errors="coerce")
        value_columns = [
            str(column) for column in data.select_dtypes(include="number").columns
            if str(column) not in {time_name, "_shared_time"}
        ]
        if not value_columns:
            warnings.append(f"{dataset_name}: нет числового значения.")
            continue
        data = data.dropna(subset=["_shared_time"])
        if data["_shared_time"].duplicated().any():
            warnings.append(f"{dataset_name}: повторяющееся время; кривая не объединена.")
            continue
        entity = entity_display_name(str(descriptor.get("entity") or "Study"))
        label = descriptor.get("manifest_name") or Path(dataset_name).name.replace("_", " ")
        selected = data[["_shared_time"] + value_columns].rename(columns={
            column: f"{entity} / {label} / {column}" for column in value_columns
        })
        result = selected if result.empty else result.merge(
            selected, on="_shared_time", how="outer", validate="one_to_one"
        )
    if not result.empty:
        result = result.sort_values("_shared_time", kind="mergesort").reset_index(drop=True)
        result = result.rename(columns={"_shared_time": "time"})
    return result, warnings
