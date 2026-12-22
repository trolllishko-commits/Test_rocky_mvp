"""Bulk-flow metrics derived from identified particle trajectories."""
from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import pandas as pd


def _vector3(value: Sequence[float], name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite components")
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise ValueError(f"{name} cannot be a zero vector")
    return vector / norm


def particle_plane_crossings(
    frame: pd.DataFrame,
    particle_id_col: str,
    time_col: str,
    x_col: str,
    y_col: str,
    z_col: str,
    *,
    plane_point: Sequence[float],
    plane_normal: Sequence[float],
    length_unit_to_m: float = 1.0,
    time_unit_to_s: float = 1.0,
    mass_col: str | None = None,
    particle_mass_kg: float | None = None,
) -> pd.DataFrame:
    """Find plane-crossing events by linear interpolation between snapshots.

    Direction is +1 when the particle crosses in the plane-normal direction,
    and -1 for the reverse crossing. Crossings exactly along a plane segment
    are ignored because the event time is not uniquely defined.
    """
    required = [particle_id_col, time_col, x_col, y_col, z_col]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError("Missing required columns: " + ", ".join(missing))
    if (mass_col is None) == (particle_mass_kg is None):
        raise ValueError("Provide exactly one of mass_col or particle_mass_kg")
    if mass_col is not None and mass_col not in frame.columns:
        raise KeyError(mass_col)
    if particle_mass_kg is not None and (not np.isfinite(particle_mass_kg) or particle_mass_kg < 0):
        raise ValueError("particle_mass_kg must be finite and non-negative")
    if (
        not np.isfinite(length_unit_to_m)
        or not np.isfinite(time_unit_to_s)
        or length_unit_to_m <= 0
        or time_unit_to_s <= 0
    ):
        raise ValueError("Unit conversion factors must be finite and positive")

    origin = np.asarray(plane_point, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("plane_point must contain three finite components")
    # The plane point is supplied in the same source length unit as x/y/z.
    # Convert it here together with all particle coordinates.
    origin = origin * float(length_unit_to_m)
    normal = _vector3(plane_normal, "plane_normal")

    data = frame.copy()
    data["_t_s"] = pd.to_numeric(data[time_col], errors="coerce") * time_unit_to_s
    for target, source in zip(("_x_m", "_y_m", "_z_m"), (x_col, y_col, z_col)):
        data[target] = pd.to_numeric(data[source], errors="coerce") * length_unit_to_m
    data = data.dropna(subset=[particle_id_col, "_t_s", "_x_m", "_y_m", "_z_m"])
    data = data.sort_values([particle_id_col, "_t_s"], kind="mergesort")
    data = data.drop_duplicates([particle_id_col, "_t_s"], keep="last")

    events: list[dict] = []
    for particle_id, group in data.groupby(particle_id_col, sort=False):
        group = group.sort_values("_t_s", kind="mergesort")
        times = group["_t_s"].to_numpy(dtype=float)
        points = group[["_x_m", "_y_m", "_z_m"]].to_numpy(dtype=float)
        signed = (points - origin) @ normal
        if mass_col is not None:
            masses = pd.to_numeric(group[mass_col], errors="coerce").to_numpy(dtype=float)
        else:
            masses = np.full(len(group), float(particle_mass_kg))
        for index in range(len(group) - 1):
            d0, d1 = float(signed[index]), float(signed[index + 1])
            if not ((d0 < 0 <= d1) or (d0 > 0 >= d1)):
                continue
            denominator = d0 - d1
            if denominator == 0:
                continue
            fraction = d0 / denominator
            crossing_time = times[index] + fraction * (times[index + 1] - times[index])
            m0, m1 = masses[index], masses[index + 1]
            mass = (
                float((1.0 - fraction) * m0 + fraction * m1)
                if np.isfinite(m0) and np.isfinite(m1)
                else np.nan
            )
            events.append({
                particle_id_col: particle_id,
                "time_s": float(crossing_time),
                "direction": 1 if d1 > d0 else -1,
                "mass_kg": mass,
                "segment_index": index,
            })
    columns = [particle_id_col, "time_s", "direction", "mass_kg", "segment_index"]
    return pd.DataFrame(events, columns=columns).sort_values("time_s").reset_index(drop=True)


def mass_flow_rate(
    crossing_events: pd.DataFrame,
    *,
    bin_width_s: float,
    time_col: str = "time_s",
    mass_col: str = "mass_kg",
    direction_col: str = "direction",
    direction: int | None = 1,
) -> pd.DataFrame:
    """Calculate signed-direction mass flow in fixed time bins from crossing events."""
    for name in (time_col, mass_col, direction_col):
        if name not in crossing_events.columns:
            raise KeyError(name)
    if not np.isfinite(bin_width_s) or bin_width_s <= 0:
        raise ValueError("bin_width_s must be positive")
    data = crossing_events.copy()
    data[time_col] = pd.to_numeric(data[time_col], errors="coerce")
    data[mass_col] = pd.to_numeric(data[mass_col], errors="coerce")
    data = data.dropna(subset=[time_col, mass_col])
    if direction is not None:
        data = data[data[direction_col] == direction]
    if data.empty:
        return pd.DataFrame(columns=["time_start_s", "time_end_s", "mass_kg", "mass_flow_kg_s", "events"])

    start = float(np.floor(data[time_col].min() / bin_width_s) * bin_width_s)
    indices = np.floor((data[time_col].to_numpy() - start) / bin_width_s).astype(int)
    data["_bin"] = indices
    grouped = data.groupby("_bin").agg(mass_kg=(mass_col, "sum"), events=(mass_col, "count"))
    full_index = range(int(indices.min()), int(indices.max()) + 1)
    grouped = grouped.reindex(full_index, fill_value=0)
    grouped.index.name = "bin"
    out = grouped.reset_index()
    out["time_start_s"] = start + out["bin"] * bin_width_s
    out["time_end_s"] = out["time_start_s"] + bin_width_s
    out["mass_flow_kg_s"] = out["mass_kg"] / bin_width_s
    return out[["time_start_s", "time_end_s", "mass_kg", "mass_flow_kg_s", "events"]]


def residence_times(
    inlet_events: pd.DataFrame,
    outlet_events: pd.DataFrame,
    particle_id_col: str,
    *,
    inlet_direction: int | None = 1,
    outlet_direction: int | None = 1,
) -> pd.DataFrame:
    """Pair each particle's first inlet event with its first later outlet event."""
    for name, frame in (("inlet_events", inlet_events), ("outlet_events", outlet_events)):
        for column in (particle_id_col, "time_s", "direction"):
            if column not in frame.columns:
                raise KeyError(f"{name} is missing {column}")

    inlet = inlet_events.copy()
    outlet = outlet_events.copy()
    inlet["time_s"] = pd.to_numeric(inlet["time_s"], errors="coerce")
    outlet["time_s"] = pd.to_numeric(outlet["time_s"], errors="coerce")
    inlet = inlet.dropna(subset=[particle_id_col, "time_s"])
    outlet = outlet.dropna(subset=[particle_id_col, "time_s"])
    if inlet_direction is not None:
        inlet = inlet[inlet["direction"] == inlet_direction]
    if outlet_direction is not None:
        outlet = outlet[outlet["direction"] == outlet_direction]

    inlet = inlet.sort_values("time_s").drop_duplicates(particle_id_col, keep="first")
    outlet_groups = {
        particle_id: group.sort_values("time_s")["time_s"].to_numpy(dtype=float)
        for particle_id, group in outlet.groupby(particle_id_col, sort=False)
    }
    rows = []
    for row in inlet[[particle_id_col, "time_s"]].itertuples(index=False, name=None):
        particle_id, inlet_time = row
        candidates = outlet_groups.get(particle_id)
        if candidates is None:
            continue
        later = candidates[candidates >= float(inlet_time)]
        if not len(later):
            continue
        outlet_time = float(later[0])
        rows.append({
            particle_id_col: particle_id,
            "inlet_time_s": float(inlet_time),
            "outlet_time_s": outlet_time,
            "residence_time_s": outlet_time - float(inlet_time),
        })
    return pd.DataFrame(
        rows,
        columns=[particle_id_col, "inlet_time_s", "outlet_time_s", "residence_time_s"],
    ).sort_values("residence_time_s").reset_index(drop=True)


def segregation_profile(
    frame: pd.DataFrame,
    position_col: str,
    diameter_col: str,
    *,
    bins: int = 20,
    weights_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Compute local size statistics along a coordinate and a mean-size gradient index.

    The reported segregation index is the population standard deviation of
    non-empty bin mean diameters divided by the global mean diameter, in percent.
    It describes spatial variation of mean particle size; it is not a universal
    industry-standard segregation index.
    """
    if position_col not in frame or diameter_col not in frame:
        raise KeyError("Position and diameter columns must exist")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if weights_col is not None and weights_col not in frame:
        raise KeyError(weights_col)

    data = pd.DataFrame({
        "position": pd.to_numeric(frame[position_col], errors="coerce"),
        "diameter": pd.to_numeric(frame[diameter_col], errors="coerce"),
    })
    if weights_col is not None:
        data["weight"] = pd.to_numeric(frame[weights_col], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["position", "diameter"])
    data = data[data["diameter"] > 0]
    if weights_col is not None:
        data = data.dropna(subset=["weight"])
        data = data[data["weight"] >= 0]
    if data.empty:
        raise ValueError("No valid positive particle diameters are available")

    if float(data["position"].min()) == float(data["position"].max()):
        center = float(data["position"].iloc[0])
        half_width = max(abs(center) * 1e-6, 0.5)
        edges = np.array([center - half_width, center + half_width], dtype=float)
        data["bin"] = 0
    else:
        data["bin"], edges = pd.cut(
            data["position"], bins=bins, labels=False,
            retbins=True, include_lowest=True,
        )
    records = []
    for bin_index, group in data.dropna(subset=["bin"]).groupby("bin", sort=True):
        diameter = group["diameter"].to_numpy(dtype=float)
        if weights_col is None:
            mean = float(diameter.mean())
            std = float(diameter.std(ddof=0))
            mass_or_number = float(len(group))
        else:
            weight = group["weight"].to_numpy(dtype=float)
            total_weight = float(weight.sum())
            mean = float(np.average(diameter, weights=weight)) if total_weight > 0 else np.nan
            std = float(np.sqrt(np.average((diameter - mean) ** 2, weights=weight))) if total_weight > 0 else np.nan
            mass_or_number = total_weight
        records.append({
            "bin": int(bin_index),
            "position_lower": float(edges[int(bin_index)]),
            "position_upper": float(edges[int(bin_index) + 1]),
            "particles": int(len(group)),
            "weight_sum": mass_or_number,
            "mean_diameter": mean,
            "diameter_std": std,
            "local_cv_pct": std / mean * 100.0 if np.isfinite(mean) and mean != 0 else np.nan,
        })
    profile = pd.DataFrame(records)
    populated = profile["mean_diameter"].dropna().to_numpy(dtype=float)
    if weights_col is None:
        global_mean = float(data["diameter"].mean())
    else:
        total_weight = float(data["weight"].sum())
        global_mean = (
            float(np.average(data["diameter"].to_numpy(dtype=float), weights=data["weight"].to_numpy(dtype=float)))
            if total_weight > 0 else float("nan")
        )
    index_pct = (
        float(populated.std(ddof=0) / global_mean * 100.0)
        if len(populated) and np.isfinite(global_mean) and global_mean > 0
        else float("nan")
    )
    metrics = {
        "particles": int(len(data)),
        "populated_bins": int(len(populated)),
        "global_mean_diameter": global_mean,
        "segregation_index_pct": index_pct,
    }
    return profile, metrics
