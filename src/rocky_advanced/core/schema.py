"""Dataset metadata and field provenance for Rocky DEM Advanced."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass(frozen=True)
class FieldInfo:
    name: str
    status: str  # available | derived | missing
    unit: str | None = None
    source: str | None = None
    description: str = ""

@dataclass
class DatasetInfo:
    name: str
    source_path: str
    source_type: str
    fields: list[FieldInfo] = field(default_factory=list)
    row_count: int | None = None
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        errors=[]
        if not self.name.strip(): errors.append("Dataset name is empty")
        if self.source_type not in {"csv","xlsx","parquet","feather","rocky_export"}:
            errors.append(f"Unsupported source type: {self.source_type}")
        for item in self.fields:
            if item.status not in {"available","derived","missing"}:
                errors.append(f"Invalid provenance status for {item.name}: {item.status}")
        return errors
