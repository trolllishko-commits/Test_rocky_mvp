# Rocky DEM 2025 R1 SP00 PrePost bridge. Read-only; run inside Rocky.
#
# Export controls:
# - PARTICLE_TIME_STEP_STRIDE: take every Nth saved result time step.
# - PARTICLE_STRIDE: take every Nth particle in each selected step.
# - EXPORT_PARTICLE_SNAPSHOTS: write x/y/z snapshot records to particles/.
# - EXPORT_GRID_FUNCTION_ARRAYS: additionally export selected grid-function arrays.
#
# Particle coordinates x/y/z are demonstrated in the official PrePost
# Scripting Getting Started page. A particle ID is exported only when a
# candidate identifier can be discovered on the runtime particle object.
# particle_index is only an index within one snapshot and is NOT a persistent ID.

import csv
import json
import os
import re
import traceback
from datetime import datetime

PARTICLE_TIME_STEP_STRIDE = 1
PARTICLE_STRIDE = 1
MAX_PARTICLES_PER_TIMESTEP = 0  # 0 means no cap
EXPORT_PARTICLE_SNAPSHOTS = True
EXPORT_GRID_FUNCTION_ARRAYS = False
GRID_FUNCTIONS_TO_EXPORT = ["Absolute Translational Velocity"]
EXPORT_CONTACT_GRID_FUNCTION_ARRAYS = False
CONTACT_GRID_FUNCTION_FILTERS = ("coordinate", "overlap", "force", "particle")


def _list(value):
    try:
        return value.tolist()
    except Exception:
        return list(value)


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")[:90] or "data"


def _export_curves(entity, entity_name, out_dir, manifest):
    try:
        names = list(entity.GetCurveNames())
    except Exception as exc:
        manifest["warnings"].append("%s.GetCurveNames: %s" % (entity_name, exc))
        return
    for name in names:
        try:
            result = entity.GetNumpyCurve(name)
            if not isinstance(result, tuple) or len(result) < 2:
                raise ValueError("GetNumpyCurve did not return (time, values)")
            x, y = _list(result[0]), _list(result[1])
            if len(x) != len(y):
                raise ValueError("X/Y lengths differ")
            filename = "%s_curve_%s.csv" % (_safe_name(entity_name), _safe_name(name))
            with open(os.path.join(out_dir, filename), "w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Time", str(name)])
                writer.writerows(zip(x, y))
            manifest["files"].append({
                "entity": entity_name, "kind": "curve", "name": str(name),
                "file": filename, "samples": len(x), "status": "available",
            })
        except Exception as exc:
            manifest["warnings"].append("%s / curve %s: %s" % (entity_name, name, exc))


def _grid_function_inventory(entity, entity_name, manifest):
    try:
        names = list(entity.GetGridFunctionNames())
        manifest["grid_functions"][entity_name] = [str(n) for n in names]
    except Exception as exc:
        manifest["warnings"].append("%s.GetGridFunctionNames: %s" % (entity_name, exc))


def _read_optional_attribute(obj, candidates):
    for name in candidates:
        try:
            value = getattr(obj, name)
            if callable(value):
                value = value()
            if value is not None and isinstance(value, (str, int, float)):
                return value, name
        except Exception:
            pass
    return None, None


def _particle_id(particle):
    # These are runtime probes, not assumed API methods. If none exists,
    # snapshots remain exportable but trajectory tracking is disabled.
    return _read_optional_attribute(
        particle,
        ("id", "ID", "particle_id", "particleId", "GetId", "GetID", "GetParticleId"),
    )


def _time_value(time_step):
    if isinstance(time_step, (int, float)):
        return float(time_step)
    value, _ = _read_optional_attribute(
        time_step, ("time", "Time", "value", "Value", "GetTime", "GetValue", "GetTimeValue", "GetElapsedTime")
    )
    if value is not None:
        try:
            return float(value)
        except Exception:
            return None
    try:
        return float(str(time_step))
    except Exception:
        return None


def _export_particle_snapshots(study, particles, out_dir, manifest):
    if not EXPORT_PARTICLE_SNAPSHOTS:
        manifest["capabilities"]["particle_snapshots_exported"] = False
        return

    stride_t = max(1, int(PARTICLE_TIME_STEP_STRIDE))
    stride_p = max(1, int(PARTICLE_STRIDE))
    max_particles = max(0, int(MAX_PARTICLES_PER_TIMESTEP))
    particle_dir = os.path.join(out_dir, "particles")
    os.makedirs(particle_dir, exist_ok=True)
    target = os.path.join(particle_dir, "particle_snapshots.csv")

    try:
        time_set = list(study.GetTimeSet())
    except Exception as exc:
        manifest["warnings"].append("Study time set unavailable: %s" % exc)
        manifest["capabilities"]["particle_snapshots_exported"] = False
        return

    rows_written = 0
    steps_written = 0
    id_attribute = None
    optional_fields = ("size", "x_axis", "y_axis", "z_axis", "orientation_angle")
    optional_field_counts = {name: 0 for name in optional_fields}
    id_available_count = 0
    id_missing_count = 0
    with open(target, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "time_step_index", "time", "particle_index", "particle_id",
            "x", "y", "z",
        ] + list(optional_fields))
        for step_index in range(0, len(time_set), stride_t):
            try:
                # IterParticles returns an iterator. Consume it incrementally
                # instead of copying the entire time step into a Python list.
                step_iterator = iter(particles.IterParticles(time_step=step_index))
            except Exception as exc:
                manifest["warnings"].append(
                    "IterParticles at time-step index %s: %s" % (step_index, exc)
                )
                continue

            step_time = _time_value(time_set[step_index])
            selected_count = 0
            step_rows = 0
            for particle_index, particle in enumerate(step_iterator):
                if particle_index % stride_p:
                    continue
                if max_particles and selected_count >= max_particles:
                    break
                selected_count += 1
                try:
                    x, y, z = float(particle.x), float(particle.y), float(particle.z)
                except Exception as exc:
                    manifest["warnings"].append(
                        "Particle coordinates unavailable at step %s, item %s: %s"
                        % (step_index, particle_index, exc)
                    )
                    continue

                particle_id, discovered_attribute = _particle_id(particle)
                if id_attribute is None and discovered_attribute:
                    id_attribute = discovered_attribute
                if particle_id is None:
                    id_missing_count += 1
                else:
                    id_available_count += 1

                optional_values = []
                for field_name in optional_fields:
                    value, _ = _read_optional_attribute(particle, (field_name,))
                    try:
                        numeric_value = float(value) if value is not None else None
                    except Exception:
                        numeric_value = None
                    if numeric_value is None:
                        optional_values.append("")
                    else:
                        optional_values.append(numeric_value)
                        optional_field_counts[field_name] += 1

                writer.writerow([
                    step_index,
                    "" if step_time is None else step_time,
                    particle_index,
                    "" if particle_id is None else particle_id,
                    x, y, z,
                ] + optional_values)
                rows_written += 1
                step_rows += 1
            if step_rows:
                steps_written += 1

    manifest["files"].append({
        "entity": "Particles", "kind": "particle_snapshots",
        "file": "particles/particle_snapshots.csv",
        "samples": rows_written, "time_steps": steps_written,
        "status": "available" if rows_written else "empty",
    })
    manifest["capabilities"]["particle_snapshots_exported"] = rows_written > 0
    manifest["particle_snapshot_schema"] = {
        "coordinate_fields": ["x", "y", "z"],
        "coordinate_unit": "native model length unit; not converted; verify the source project unit system",
        "time_field": "time",
        "time_unit": "native simulation time unit; verify the source project unit system; blank if timestep value is unavailable",
        "particle_index_scope": "within one snapshot only; not a persistent particle identifier",
        "stable_particle_id_available": bool(id_attribute and id_missing_count == 0 and id_available_count > 0),
        "particle_id_runtime_attribute": id_attribute,
        "particle_id_values": id_available_count,
        "particle_id_missing_values": id_missing_count,
        "optional_particle_fields": {
            name: {
                "available_values": optional_field_counts[name],
                "total_rows": rows_written,
                "availability": (
                    "available" if optional_field_counts[name] == rows_written
                    else "partial" if optional_field_counts[name] > 0
                    else "unavailable"
                ),
            }
            for name in optional_fields
        },
        "optional_particle_field_unit_note": (
            "Optional size/orientation fields are written without unit conversion. "
            "Their units/semantics must be verified for the source model and particle type."
        ),
        "time_step_stride": stride_t,
        "particle_stride": stride_p,
        "max_particles_per_timestep": max_particles,
    }
    if rows_written == 0:
        manifest["warnings"].append("No particle snapshots were exported.")
    elif not manifest["particle_snapshot_schema"]["stable_particle_id_available"]:
        manifest["warnings"].append(
            "No stable particle ID was confirmed for every exported row. "
            "Do not interpret particle_index as a cross-time particle identity."
        )


def _export_grid_function_arrays(particles, out_dir, manifest):
    if not EXPORT_GRID_FUNCTION_ARRAYS:
        return
    available = manifest.get("grid_functions", {}).get("Particles", [])
    selected = [name for name in GRID_FUNCTIONS_TO_EXPORT if name in available]
    if not selected:
        manifest["warnings"].append(
            "None of the configured grid functions are available on Particles."
        )
        return

    target_dir = os.path.join(out_dir, "grid_functions")
    os.makedirs(target_dir, exist_ok=True)
    try:
        time_set = list(particles.GetTimeSet())
    except Exception as exc:
        manifest["warnings"].append("Particle time set unavailable for grid functions: %s" % exc)
        return

    for name in selected:
        try:
            grid_function = particles.GetGridFunction(name)
        except Exception as exc:
            manifest["warnings"].append("GetGridFunction(%s): %s" % (name, exc))
            continue
        for step_index in range(0, len(time_set), max(1, int(PARTICLE_TIME_STEP_STRIDE))):
            try:
                values = _list(grid_function.GetArray(time_step=time_set[step_index]))
                filename = "%s_step_%06d.csv" % (_safe_name(name), step_index)
                filepath = os.path.join(target_dir, filename)
                with open(filepath, "w", newline="", encoding="utf-8-sig") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["array_index", "value"])
                    writer.writerows(enumerate(values))
                manifest["files"].append({
                    "entity": "Particles", "kind": "grid_function_array",
                    "name": str(name), "time_step_index": step_index,
                    "file": "grid_functions/" + filename,
                    "samples": len(values), "status": "available",
                })
            except Exception as exc:
                manifest["warnings"].append(
                    "Grid function %s at step %s: %s" % (name, step_index, exc)
                )



def _export_contact_grid_function_arrays(contact_data, study, out_dir, manifest):
    """Export selected contact grid-function arrays with aligned array indices.

    Contact result arrays may be large. This is intentionally opt-in and uses
    the particle time-step stride. GetArray receives the corresponding Rocky ITimeStep object. Each CSV file contains arrays from one
    saved time step; arrays with incompatible lengths are written separately.
    """
    if not EXPORT_CONTACT_GRID_FUNCTION_ARRAYS:
        return

    available = manifest.get("grid_functions", {}).get("ContactData", [])
    selected = [
        name for name in available
        if any(token in str(name).lower() for token in CONTACT_GRID_FUNCTION_FILTERS)
    ]
    if not selected:
        manifest["warnings"].append(
            "Contact grid functions were requested, but no names matched the configured filters."
        )
        return

    try:
        time_set = list(study.GetTimeSet())
    except Exception as exc:
        manifest["warnings"].append("Study time set unavailable for contact arrays: %s" % exc)
        return

    grid_functions = {}
    for name in selected:
        try:
            grid_functions[name] = contact_data.GetGridFunction(name)
        except Exception as exc:
            manifest["warnings"].append("Contact GetGridFunction(%s): %s" % (name, exc))

    target_dir = os.path.join(out_dir, "contacts")
    os.makedirs(target_dir, exist_ok=True)
    for step_index in range(0, len(time_set), max(1, int(PARTICLE_TIME_STEP_STRIDE))):
        arrays = {}
        for name, grid_function in grid_functions.items():
            try:
                arrays[str(name)] = _list(grid_function.GetArray(time_step=time_set[step_index]))
            except Exception as exc:
                manifest["warnings"].append(
                    "Contact grid function %s at step %s: %s" % (name, step_index, exc)
                )
        if not arrays:
            continue

        lengths = set(len(values) for values in arrays.values())
        if len(lengths) == 1:
            length = next(iter(lengths))
            filename = "contact_properties_step_%06d.csv" % step_index
            filepath = os.path.join(target_dir, filename)
            names = list(arrays)
            with open(filepath, "w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(["array_index"] + names)
                for index in range(length):
                    writer.writerow([index] + [arrays[name][index] for name in names])
            manifest["files"].append({
                "entity": "ContactData", "kind": "contact_grid_functions",
                "time_step_index": step_index,
                "file": "contacts/" + filename,
                "fields": names, "samples": length, "status": "available",
            })
        else:
            for name, values in arrays.items():
                filename = "%s_step_%06d.csv" % (_safe_name(name), step_index)
                filepath = os.path.join(target_dir, filename)
                with open(filepath, "w", newline="", encoding="utf-8-sig") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["array_index", str(name)])
                    writer.writerows(enumerate(values))
                manifest["files"].append({
                    "entity": "ContactData", "kind": "contact_grid_function",
                    "name": name, "time_step_index": step_index,
                    "file": "contacts/" + filename,
                    "samples": len(values), "status": "available",
                })
            manifest["warnings"].append(
                "Contact grid-function arrays had different lengths at step %s; "
                "they were exported separately and must not be joined by row order."
                % step_index
            )


def main():
    if "app" not in globals():
        raise RuntimeError("Run this script from the Rocky PrePost Scripts panel")
    project = app.GetProject()
    if project is None:
        raise RuntimeError("No Rocky project is currently open")

    project_filename = project.GetProjectFilename()
    if not project_filename:
        raise RuntimeError(
            "The Rocky project has not been saved yet. "
            "Save the project first so the export folder can be created beside the .rocky file."
        )

    # GetProjectFilename() returns the active project's filename. Resolve it
    # before creating the export directory so output is independent of the
    # user's home directory and the script's own location.
    project_filename = os.path.abspath(os.path.expanduser(str(project_filename)))
    project_dir = os.path.dirname(project_filename)
    if not os.path.isdir(project_dir):
        raise RuntimeError(
            "Could not locate the Rocky project directory: %s" % project_dir
        )

    out_dir = os.path.join(project_dir, "Rocky_Advanced_Export")
    os.makedirs(out_dir, exist_ok=True)

    study = project.GetStudy()
    manifest = {
        "application": "Ansys Rocky DEM",
        "target_release": "2025 R1 SP00",
        "source_project": project_filename,
        "export_directory": out_dir,
        "exported_at": datetime.now().isoformat(),
        "mode": "read_only",
        "files": [],
        "warnings": [],
        "grid_functions": {},
        "capabilities": {},
    }

    try:
        manifest["capabilities"]["has_results"] = bool(study.HasResults())
    except Exception:
        manifest["capabilities"]["has_results"] = None

    particles = study.GetParticles()
    manifest["capabilities"]["particles"] = particles is not None
    _export_curves(particles, "Particles", out_dir, manifest)
    _grid_function_inventory(particles, "Particles", manifest)
    _export_particle_snapshots(study, particles, out_dir, manifest)
    _export_grid_function_arrays(particles, out_dir, manifest)

    try:
        contact_data = study.GetContactData()
        manifest["capabilities"]["contact_data_object"] = contact_data is not None
        try:
            manifest["capabilities"]["contact_collection_enabled"] = bool(
                contact_data.GetCollectContactsData()
            )
        except Exception:
            try:
                manifest["capabilities"]["contact_collection_enabled"] = bool(
                    contact_data.IsCollectContactsDataEnabled()
                )
            except Exception:
                manifest["capabilities"]["contact_collection_enabled"] = None
        _export_curves(contact_data, "ContactData", out_dir, manifest)
        _grid_function_inventory(contact_data, "ContactData", manifest)
        _export_contact_grid_function_arrays(contact_data, study, out_dir, manifest)
    except Exception as exc:
        manifest["capabilities"]["contact_data_object"] = False
        manifest["warnings"].append("Contact data unavailable: %s" % exc)

    manifest["notes"] = [
        "Only documented GetCurveNames/GetNumpyCurve data is exported as curves.",
        "Particle x/y/z coordinates are read from IterParticles(time_step).",
        "Particle size and orientation fields (size, x_axis, y_axis, z_axis, orientation_angle) are runtime-probed and exported when available.",
        "Optional size/orientation values are not converted; verify their units and interpretation for each particle type.",
        "Particle identifiers are runtime-probed and are not assumed to exist.",
        "particle_index is local to one snapshot and must not be used for trajectory matching.",
        "Particle grid-function array export is opt-in via EXPORT_GRID_FUNCTION_ARRAYS.",
        "Contact grid-function export is opt-in via EXPORT_CONTACT_GRID_FUNCTION_ARRAYS; available arrays are only exported when the requested properties were saved.",
        "Contact histories depend on contact-data collection settings in the source Rocky study.",
        "Export folder is created beside the saved .rocky project file as Rocky_Advanced_Export.",
        "The bridge is read-only and does not modify the Rocky project or simulation results.",
    ]
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)

    print(
        "Rocky Advanced export:", out_dir,
        "files:", len(manifest["files"]),
        "warnings:", len(manifest["warnings"]),
    )


try:
    main()
except Exception:
    print(traceback.format_exc())
    raise
