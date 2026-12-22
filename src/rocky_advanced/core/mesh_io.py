"""Minimal, dependency-free STL surface mesh reader."""
from __future__ import annotations

from pathlib import Path
import numpy as np


MAX_STL_TRIANGLES = 1_000_000
MAX_STL_FILE_BYTES = 256 * 1024 * 1024


def read_stl(path: str | Path, *, max_triangles: int = MAX_STL_TRIANGLES) -> tuple[np.ndarray, np.ndarray]:
    """Read binary or ASCII STL and return triangle vertices and face indices.

    STL does not encode physical units. The caller must ask the user to provide
    a scale factor in the coordinate system of the simulation point cloud.
    The returned vertices are not translated, scaled, or otherwise modified.
    """
    source = Path(path)
    if max_triangles < 1:
        raise ValueError("max_triangles must be positive")
    file_size = source.stat().st_size
    if file_size > MAX_STL_FILE_BYTES:
        raise ValueError(
            f"STL file is {file_size / (1024 * 1024):.1f} MiB; "
            f"limit is {MAX_STL_FILE_BYTES / (1024 * 1024):.0f} MiB"
        )
    raw = source.read_bytes()
    if len(raw) < 15:
        raise ValueError("STL file is empty or too small")

    vertices: np.ndarray
    binary_count = None
    if len(raw) >= 84:
        binary_count = int.from_bytes(raw[80:84], byteorder="little", signed=False)
        expected_size = 84 + 50 * binary_count
    else:
        expected_size = -1

    if binary_count is not None and expected_size == len(raw):
        if binary_count == 0:
            raise ValueError("STL contains no triangles")
        if binary_count > max_triangles:
            raise ValueError(
                f"STL contains {binary_count:,} triangles; limit is {max_triangles:,}"
            )
        triangle_dtype = np.dtype([
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ])
        records = np.frombuffer(raw, dtype=triangle_dtype, count=binary_count, offset=84)
        vertices = np.asarray(records["vertices"], dtype=np.float64).reshape(-1, 3)
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("File is neither a valid binary nor UTF-8 ASCII STL") from exc
        points: list[tuple[float, float, float]] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            parts = line.strip().split()
            if not parts or parts[0].lower() != "vertex":
                continue
            if len(parts) != 4:
                raise ValueError(f"Invalid vertex record at line {line_number}")
            try:
                points.append((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError as exc:
                raise ValueError(f"Invalid vertex coordinate at line {line_number}") from exc
            if len(points) > max_triangles * 3:
                raise ValueError(
                    f"STL exceeds the limit of {max_triangles:,} triangles"
                )
        if not points or len(points) % 3:
            raise ValueError("ASCII STL must contain complete triangle vertex records")
        vertices = np.asarray(points, dtype=np.float64)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("STL vertex data has an invalid shape")
    if not np.isfinite(vertices).all():
        raise ValueError("STL contains non-finite vertex coordinates")

    face_count = len(vertices) // 3
    if face_count > max_triangles:
        raise ValueError(
            f"STL contains {face_count:,} triangles; limit is {max_triangles:,}"
        )
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    return vertices, faces
