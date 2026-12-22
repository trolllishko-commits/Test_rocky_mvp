"""Explicit engineering metrics. Functions never infer missing physical inputs."""
from __future__ import annotations
import numpy as np
import pandas as pd

def coefficient_of_variation(values, ddof: int = 1) -> float:
    x=pd.to_numeric(pd.Series(values),errors="coerce").to_numpy(dtype=float)
    x=x[np.isfinite(x)]
    if len(x) <= ddof: return float("nan")
    mean=float(x.mean())
    return float(np.std(x,ddof=ddof)/abs(mean)*100) if mean else float("nan")

def particle_size_distribution(diameters, bins=30, weights=None) -> pd.DataFrame:
    d=pd.to_numeric(pd.Series(diameters),errors="coerce").to_numpy(dtype=float)
    mask=np.isfinite(d)&(d>0); d=d[mask]
    if not len(d): return pd.DataFrame(columns=["size_lower","size_upper","count","fraction_pct","cumulative_pct"])
    w=None
    if weights is not None:
        raw=pd.to_numeric(pd.Series(weights),errors="coerce").to_numpy(dtype=float)
        if len(raw)!=len(mask): raise ValueError("weights and diameters must have equal length")
        w=raw[mask]
        w=np.where(np.isfinite(w)&(w>=0),w,0)
    count,edges=np.histogram(d,bins=bins,weights=w)
    total=float(count.sum())
    fraction=count/total*100 if total else np.zeros(len(count))
    return pd.DataFrame({"size_lower":edges[:-1],"size_upper":edges[1:],"count":count,
                         "fraction_pct":fraction,"cumulative_pct":np.cumsum(fraction)})

def coordination_number(contact_pairs: pd.DataFrame, particle_a: str, particle_b: str) -> dict:
    if particle_a not in contact_pairs or particle_b not in contact_pairs:
        raise KeyError("Both particle ID columns must exist")
    pairs=contact_pairs[[particle_a,particle_b]].dropna()
    degree=pd.concat([pairs[particle_a],pairs[particle_b]]).value_counts()
    return {"contact_pairs":int(len(pairs)),"participating_particles":int(degree.size),
            "mean_coordination":float(degree.mean()) if len(degree) else float("nan"),
            "max_coordination":int(degree.max()) if len(degree) else 0}

def mixing_cv_by_region(frame: pd.DataFrame, value_column: str, region_column: str) -> pd.DataFrame:
    if value_column not in frame or region_column not in frame: raise KeyError("Requested columns are missing")
    rows=[]
    for region, group in frame.groupby(region_column,dropna=False):
        vals=pd.to_numeric(group[value_column],errors="coerce").dropna()
        rows.append({"region":region,"samples":len(vals),"mean":vals.mean(),
                     "std":vals.std(ddof=1),"cv_pct":coefficient_of_variation(vals)})
    return pd.DataFrame(rows)
