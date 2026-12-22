from rocky_advanced.ui.import_worker import ImportWorker
from rocky_advanced.ui.workspace_worker import WorkspaceLoadWorker


def ascii_triangle():
    return """solid triangle
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
endsolid triangle
"""


def test_import_worker_loads_stl_geometry_as_dataset(tmp_path):
    source = tmp_path / "geometry.stl"
    source.write_text(ascii_triangle(), encoding="utf-8")
    worker = ImportWorker(paths=[str(source)])
    results = []
    worker.signals.finished.connect(results.append)

    worker.run()

    assert len(results) == 1
    dataset = results[0]["datasets"][0]
    assert dataset["source_kind"] == "stl_mesh"
    assert dataset["frame"][["x", "y", "z"]].values.tolist() == [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    assert dataset["geometry"]["faces"].tolist() == [[0, 1, 2]]
    assert dataset["geometry"]["units"] == "unspecified"


def test_workspace_worker_restores_stl_geometry(tmp_path):
    source = tmp_path / "geometry.stl"
    source.write_text(ascii_triangle(), encoding="utf-8")
    worker = WorkspaceLoadWorker(datasets=[{
        "name": "Geometry",
        "source_kind": "stl_mesh",
        "source_path": str(source),
        "source_key": "",
        "pipeline": {"steps": []},
    }])
    results = []
    worker.signals.finished.connect(results.append)

    worker.run()

    assert len(results) == 1
    dataset = results[0]["datasets"][0]
    assert dataset["name"] == "Geometry"
    assert dataset["geometry"]["faces"].shape == (1, 3)
    assert len(dataset["frame"]) == 3
