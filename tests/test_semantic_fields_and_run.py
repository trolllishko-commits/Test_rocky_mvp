import pandas as pd

from rocky_advanced.core.field_catalog import (
    is_particle_id_candidate, preferred_particle_field, validate_particle_id_field,
)
from rocky_advanced.core.run_workspace import (
    describe_rocky_export_tables, combine_curve_datasets, combine_snapshot_datasets,
)


def test_particle_size_and_snapshot_indexes_are_not_particle_ids():
    assert not is_particle_id_candidate("particle_size", pd.Series([0.1, 0.2]))
    assert not is_particle_id_candidate("particle_index", pd.Series([0, 1]))
    assert not is_particle_id_candidate("array_index", pd.Series([0, 1]))


def test_particle_id_must_be_complete_and_stable_between_time_steps():
    frame = pd.DataFrame({
        "particle_id": [10, 11, 10, 11, 10, 11],
        "time": [0.0, 0.0, 0.1, 0.1, 0.2, 0.2],
    })
    assert preferred_particle_field(frame, "id") == "particle_id"
    assert validate_particle_id_field(frame, "particle_id", "time")[0]


def test_partial_or_blank_particle_id_is_rejected():
    frame = pd.DataFrame({"particle_id": [1, None, 1], "time": [0.0, 0.1, 0.2]})
    valid, message = validate_particle_id_field(frame, "particle_id", "time")
    assert not valid and "не полностью" in message.lower()


def test_duplicate_ids_inside_snapshot_are_rejected():
    frame = pd.DataFrame({"particle_id": [1, 1, 2, 2], "time": [0.0, 0.0, 0.1, 0.1]})
    valid, message = validate_particle_id_field(frame, "particle_id", "time")
    assert not valid and "не уникален" in message.lower()


def test_manifest_classifies_particle_and_contact_arrays(tmp_path):
    tables = {
        "particles/particle_snapshots": pd.DataFrame({
            "time_step_index": [0, 0, 1, 1], "time": [0.0, 0.0, 0.1, 0.1],
            "particle_id": [1, 2, 1, 2], "x": [0.0, 1.0, 0.1, 1.1],
        }),
        "contacts/contact_properties_step_000001": pd.DataFrame({
            "array_index": [0, 1], "normal_force": [1.0, 2.0],
        }),
    }
    manifest = {"files": [
        {"entity": "Particles", "kind": "particle_snapshots", "file": "particles/particle_snapshots.csv"},
        {"entity": "ContactData", "kind": "contact_grid_functions",
         "file": "contacts/contact_properties_step_000001.csv", "time_step_index": 1},
    ]}
    datasets = describe_rocky_export_tables(tables, manifest, tmp_path)
    assert datasets[0]["entity"] == "Particles"
    assert datasets[1]["entity"] == "ContactData"
    assert datasets[1]["frame"]["_time_step_index"].iloc[0] == 1
    assert "particle_id" not in datasets[1]["frame"].columns


def test_contact_snapshots_stack_but_do_not_join_by_array_index():
    frames = [
        ("s0", pd.DataFrame({"array_index": [0, 1], "force": [1, 2], "_time_step_index": [0, 0]})),
        ("s1", pd.DataFrame({"array_index": [0, 1], "force": [3, 4], "_time_step_index": [1, 1]})),
    ]
    combined, warnings = combine_snapshot_datasets(frames)
    assert warnings == []
    assert len(combined) == 4
    assert combined["_time_step_index"].tolist() == [0, 0, 1, 1]


def test_curve_tables_join_by_physical_time_not_row_order():
    curves = [
        ("p", pd.DataFrame({"Time": [0.0, 0.1], "Count": [4, 5]}), {"entity": "Particles"}),
        ("c", pd.DataFrame({"Time": [0.1, 0.2], "Force": [2.0, 3.0]}), {"entity": "ContactData"}),
    ]
    combined, warnings = combine_curve_datasets(curves)
    assert not warnings
    assert combined["time"].tolist() == [0.0, 0.1, 0.2]
    assert combined.iloc[0, 1] == 4
    assert combined.iloc[2, 2] == 3.0
