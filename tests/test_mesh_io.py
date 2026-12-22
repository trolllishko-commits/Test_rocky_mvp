import struct

import numpy as np
import pytest

from rocky_advanced.core.mesh_io import read_stl


def binary_stl(vertices):
    normal = (0.0, 0.0, 1.0)
    header = b"Rocky DEM Advanced test STL".ljust(80, b"\0")
    record = struct.pack("<12fH", *normal, *vertices[0], *vertices[1], *vertices[2], 0)
    return header + struct.pack("<I", 1) + record


def test_read_ascii_stl(tmp_path):
    path = tmp_path / "triangle_ascii.stl"
    path.write_text(
        """solid triangle
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
endsolid triangle
""",
        encoding="utf-8",
    )
    vertices, faces = read_stl(path)
    assert vertices.shape == (3, 3)
    assert faces.tolist() == [[0, 1, 2]]
    assert np.allclose(vertices[2], [0, 1, 0])


def test_read_binary_stl(tmp_path):
    path = tmp_path / "triangle_binary.stl"
    path.write_bytes(binary_stl([
        (0.0, 0.0, 0.0),
        (2.0, 0.0, 0.0),
        (0.0, 3.0, 0.0),
    ]))
    vertices, faces = read_stl(path)
    assert vertices.shape == (3, 3)
    assert faces.tolist() == [[0, 1, 2]]
    assert np.allclose(vertices[1], [2, 0, 0])


def test_read_stl_does_not_apply_implicit_units_or_scale(tmp_path):
    path = tmp_path / "triangle.stl"
    path.write_bytes(binary_stl([
        (0.0, 0.0, 0.0),
        (1000.0, 0.0, 0.0),
        (0.0, 1000.0, 0.0),
    ]))
    vertices, _ = read_stl(path)
    assert vertices[1, 0] == 1000.0


def test_read_stl_rejects_malformed_and_empty_files(tmp_path):
    malformed = tmp_path / "malformed.stl"
    malformed.write_text("solid bad\nvertex 0 0\nendsolid bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid vertex record"):
        read_stl(malformed)

    empty = tmp_path / "empty.stl"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="too small"):
        read_stl(empty)


def test_read_binary_stl_respects_triangle_limit(tmp_path):
    path = tmp_path / "triangle_binary.stl"
    path.write_bytes(binary_stl([
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ]))
    with pytest.raises(ValueError, match="must be positive"):
        read_stl(path, max_triangles=0)
