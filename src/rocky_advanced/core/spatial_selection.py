"""Reusable geometric selections for point- and particle-based datasets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def _vector(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain three finite values")
    return result


@dataclass
class SpatialSelection:
    """A serializable geometric selection that never mutates the source frame."""

    name: str
    kind: str
    coordinate_columns: list[str]
    parameters: dict[str, Any] = field(default_factory=dict)

    SUPPORTED_KINDS = {"box", "sphere", "cylinder", "plane"}

    def validate(self, frame: pd.DataFrame | None = None) -> None:
        if not self.name.strip():
            raise ValueError("Selection name cannot be empty")
        if self.kind not in self.SUPPORTED_KINDS:
            raise ValueError(f"Unsupported spatial selection: {self.kind}")
        if len(self.coordinate_columns) != 3 or len(set(self.coordinate_columns)) != 3:
            raise ValueError("Select exactly three distinct coordinate columns")
        if frame is not None:
            missing = [c for c in self.coordinate_columns if c not in frame.columns]
            if missing:
                raise KeyError("Missing coordinate columns: " + ", ".join(missing))

        p = self.parameters
        if self.kind == "box":
            lower = _vector(p.get("lower"), "lower")
            upper = _vector(p.get("upper"), "upper")
            if np.any(lower > upper):
                raise ValueError("Box lower bounds must not exceed upper bounds")
        elif self.kind == "sphere":
            _vector(p.get("center"), "center")
            radius = float(p.get("radius"))
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Sphere radius must be positive")
        elif self.kind == "cylinder":
            _vector(p.get("origin"), "origin")
            axis = _vector(p.get("axis"), "axis")
            if np.linalg.norm(axis) == 0:
                raise ValueError("Cylinder axis cannot be zero")
            radius = float(p.get("radius"))
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Cylinder radius must be positive")
            start = float(p.get("axial_min"))
            end = float(p.get("axial_max"))
            if not np.isfinite([start, end]).all() or start > end:
                raise ValueError("Cylinder axial_min must not exceed axial_max")
        elif self.kind == "plane":
            _vector(p.get("origin"), "origin")
            normal = _vector(p.get("normal"), "normal")
            if np.linalg.norm(normal) == 0:
                raise ValueError("Plane normal cannot be zero")
            if p.get("side", "positive") not in {"positive", "negative"}:
                raise ValueError("Plane side must be 'positive' or 'negative'")

    def mask(self, frame: pd.DataFrame) -> pd.Series:
        self.validate(frame)
        xyz = frame[self.coordinate_columns].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=float)
        valid = np.isfinite(xyz).all(axis=1)
        p = self.parameters

        if self.kind == "box":
            lower = _vector(p["lower"], "lower")
            upper = _vector(p["upper"], "upper")
            selected = valid & np.all((xyz >= lower) & (xyz <= upper), axis=1)
        elif self.kind == "sphere":
            center = _vector(p["center"], "center")
            radius = float(p["radius"])
            selected = valid & (np.linalg.norm(xyz - center, axis=1) <= radius)
        elif self.kind == "cylinder":
            origin = _vector(p["origin"], "origin")
            axis = _vector(p["axis"], "axis")
            axis = axis / np.linalg.norm(axis)
            delta = xyz - origin
            axial = delta @ axis
            radial_vector = delta - np.outer(axial, axis)
            radial = np.linalg.norm(radial_vector, axis=1)
            selected = (
                valid
                & (radial <= float(p["radius"]))
                & (axial >= float(p["axial_min"]))
                & (axial <= float(p["axial_max"]))
            )
        else:
            origin = _vector(p["origin"], "origin")
            normal = _vector(p["normal"], "normal")
            normal = normal / np.linalg.norm(normal)
            signed_distance = (xyz - origin) @ normal
            if p.get("side", "positive") == "positive":
                selected = valid & (signed_distance >= 0)
            else:
                selected = valid & (signed_distance <= 0)

        return pd.Series(selected, index=frame.index, name=self.name)

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[self.mask(frame)].copy()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpatialSelection":
        selection = cls(
            name=str(data.get("name", "Selection")),
            kind=str(data.get("kind", "")),
            coordinate_columns=list(data.get("coordinate_columns", [])),
            parameters=dict(data.get("parameters", {})),
        )
        selection.validate()
        return selection
