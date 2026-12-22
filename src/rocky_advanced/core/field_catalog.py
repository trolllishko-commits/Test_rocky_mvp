"""Semantic field recognition for DEM result tables."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd


_PARTICLE_ID_NAMES = {"particleid", "idparticle", "particleidentifier", "particleidnumber", "id"}
_LOCAL_INDEX_NAMES = {"particleindex", "arrayindex", "snapshotrow", "rowindex", "timestepindex", "timeindex", "stepindex"}
_PHYSICAL_TIME_NAMES = {"time", "times", "timevalue", "simulationtime", "timeseconds", "timeinseconds"}
_COORDINATE_NAMES = {
    "x": {"x", "coordinatex", "positionx", "xcoordinate", "xm"},
    "y": {"y", "coordinatey", "positiony", "ycoordinate", "ym"},
    "z": {"z", "coordinatez", "positionz", "zcoordinate", "zm"},
}


def normalize_field_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def is_local_index_field(name: Any) -> bool:
    normalized = normalize_field_name(name)
    return normalized in _LOCAL_INDEX_NAMES or normalized.endswith("index")


def is_particle_id_candidate(name: Any, values: pd.Series | None = None) -> bool:
    normalized = normalize_field_name(name)
    if normalized in _LOCAL_INDEX_NAMES or normalized.endswith("index"):
        return False
    if any(token in normalized for token in ("size", "diameter", "radius", "volume", "mass", "time", "step")):
        return False
    if normalized not in _PARTICLE_ID_NAMES:
        return False
    if values is None:
        return True
    if pd.api.types.is_bool_dtype(values.dtype):
        return False
    valid = values.notna()
    if pd.api.types.is_object_dtype(values.dtype) or pd.api.types.is_string_dtype(values.dtype):
        valid &= values.astype("string").str.strip().ne("").fillna(False)
    return bool(valid.any())


def is_physical_time_candidate(name: Any) -> bool:
    return normalize_field_name(name) in _PHYSICAL_TIME_NAMES


def coordinate_axis(name: Any) -> str | None:
    normalized = normalize_field_name(name)
    for axis, aliases in _COORDINATE_NAMES.items():
        if normalized in aliases:
            return axis
    return None


def _field_group(name: str, series: pd.Series) -> tuple[str, str]:
    normalized = normalize_field_name(name)
    if is_particle_id_candidate(name, series):
        return "Идентификаторы", "Кандидат ID частицы"
    if is_local_index_field(name):
        return "Служебные индексы", "Индекс записи / снимка; не ID частицы"
    if is_physical_time_candidate(name):
        return "Время", "Физическое время"
    axis = coordinate_axis(name)
    if axis:
        return "Координаты", f"Координата {axis.upper()}"
    if any(token in normalized for token in ("velocity", "speed", "acceleration", "omega", "angularvelocity")) or normalized in {"vx", "vy", "vz", "wx", "wy", "wz"}:
        return "Кинематика", "Скорость / ускорение / угловая скорость"
    if any(token in normalized for token in ("size", "diameter", "radius", "volume", "mass")):
        return "Размер и масса", "Размерная или массовая характеристика"
    if any(token in normalized for token in ("force", "overlap", "contact", "torque", "moment")):
        return "Контакты и силы", "Контактная или силовая характеристика"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return "Числовые свойства", "Числовое поле"
    return "Прочие свойства", "Категориальное поле"


def group_fields(frame: pd.DataFrame | None) -> dict[str, list[tuple[str, str, str]]]:
    groups: dict[str, list[tuple[str, str, str]]] = {}
    if frame is None:
        return groups
    for column in frame.columns:
        name = str(column)
        group, description = _field_group(name, frame[column])
        groups.setdefault(group, []).append((name, str(frame[column].dtype), description))
    return groups


def preferred_particle_field(frame: pd.DataFrame, role: str) -> str | None:
    normalized = {normalize_field_name(str(column)): str(column) for column in frame.columns}
    aliases = {
        "id": ("particleid", "idparticle", "particleidentifier", "id"),
        "time": ("time", "times", "timevalue", "simulationtime", "timeseconds"),
        "x": ("x", "coordinatex", "positionx", "xcoordinate", "xm"),
        "y": ("y", "coordinatey", "positiony", "ycoordinate", "ym"),
        "z": ("z", "coordinatez", "positionz", "zcoordinate", "zm"),
    }
    for candidate in aliases.get(role, ()):
        name = normalized.get(candidate)
        if name is None:
            continue
        if role == "id" and not is_particle_id_candidate(name, frame[name]):
            continue
        if role == "time" and not is_physical_time_candidate(name):
            continue
        if role in {"x", "y", "z"} and not pd.api.types.is_numeric_dtype(frame[name].dtype):
            continue
        return name
    return None


def validate_particle_id_field(frame: pd.DataFrame, id_column: str, time_column: str) -> tuple[bool, str]:
    if id_column not in frame.columns:
        return False, f"Поле ID не найдено: {id_column}"
    if not is_particle_id_candidate(id_column, frame[id_column]):
        return False, "Это поле не является ID частицы. Size/index-поля использовать нельзя."
    if time_column not in frame.columns or not is_physical_time_candidate(time_column):
        return False, "Для построения траекторий требуется физическое время, а не индекс шага."

    ids = frame[id_column]
    valid_id = ids.notna()
    if pd.api.types.is_object_dtype(ids.dtype) or pd.api.types.is_string_dtype(ids.dtype):
        valid_id &= ids.astype("string").str.strip().ne("").fillna(False)
    times = pd.to_numeric(frame[time_column], errors="coerce")
    if int(valid_id.sum()) != len(frame):
        return False, (
            f"Поле ID заполнено не полностью: {int(valid_id.sum()):,} из {len(frame):,} записей. "
            "Неполный ID нельзя считать устойчивым."
        )
    if int(times.notna().sum()) != len(frame):
        return False, "Физическое время отсутствует у части записей."
    if times.nunique() < 2:
        return False, "Для траектории нужны как минимум два сохранённых физических момента времени."
    data = pd.DataFrame({"id": ids, "time": times})
    per_step = data.groupby("time")["id"].agg(["size", "nunique"])
    if (per_step["size"] != per_step["nunique"]).any():
        return False, "ID не уникален внутри одного временного снимка."
    repeated = data.groupby("id", dropna=False)["time"].nunique()
    if not (repeated >= 2).any():
        return False, "Одинаковые ID не повторяются между временными шагами: траектории не восстановить."
    return True, "ID уникален внутри снимка и повторяется между временными шагами."
