"""Reusable export presets for tabular simulation datasets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
from typing import Any

import pandas as pd


@dataclass
class ExportPreset:
    """A portable, source-independent export selection."""

    name: str = "Default export"
    columns: list[str] = field(default_factory=list)
    time_column: str | None = None
    time_start: float | None = None
    time_end: float | None = None

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("Export preset name cannot be empty")
        if self.time_column is None and (self.time_start is not None or self.time_end is not None):
            raise ValueError("A time column is required when a time range is set")
        if self.time_start is not None and self.time_end is not None and self.time_start > self.time_end:
            raise ValueError("Time range start cannot be greater than end")

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        self.validate()
        missing = [column for column in self.columns if column not in frame.columns]
        if missing:
            raise KeyError("Preset references missing columns: " + ", ".join(missing))
        result = frame
        if self.time_column is not None:
            if self.time_column not in frame.columns:
                raise KeyError(f"Time column not found: {self.time_column}")
            times = pd.to_numeric(frame[self.time_column], errors="coerce")
            mask = times.notna()
            if self.time_start is not None:
                mask &= times >= self.time_start
            if self.time_end is not None:
                mask &= times <= self.time_end
            result = frame.loc[mask]
        if self.columns:
            result = result.loc[:, self.columns]
        return result.copy()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExportPreset":
        preset = cls(
            name=str(data.get("name", "Default export")),
            columns=list(data.get("columns", [])),
            time_column=data.get("time_column"),
            time_start=data.get("time_start"),
            time_end=data.get("time_end"),
        )
        preset.validate()
        return preset

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix.lower() != ".json":
            raise ValueError("Export preset must be saved as JSON")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ExportPreset":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid export preset file")
        return cls.from_dict(data)


def export_with_preset(
    frame: pd.DataFrame,
    path: str | Path,
    preset: ExportPreset,
) -> Path:
    """Apply a preset and export to CSV, XLSX or Parquet."""
    target = Path(path)
    data = preset.apply(frame)
    suffix = target.suffix.lower()
    target.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        data.to_csv(target, index=False, encoding="utf-8-sig")
    elif suffix == ".xlsx":
        data.to_excel(target, index=False)
    elif suffix == ".parquet":
        data.to_parquet(target, index=False)
    else:
        raise ValueError(f"Unsupported export format: {suffix}")
    return target
