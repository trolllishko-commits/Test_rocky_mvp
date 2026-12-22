from __future__ import annotations
import numpy as np
import pandas as pd
TIME_NAMES={"time","time_s","time (s)","simulation time","t","timestep","time_step","time step"}
def time_column(df): return next((c for c in df.columns if str(c).strip().lower() in TIME_NAMES),None)
def numeric_summary(df):
 n=df.select_dtypes(include="number")
 if n.empty:return pd.DataFrame()
 out=n.describe(percentiles=[.05,.25,.5,.75,.95]).T;out["missing"]=df[n.columns].isna().sum();out["missing_pct"]=df[n.columns].isna().mean()*100
 return out.reset_index(names="parameter")
def size_distribution(values,bins=20):
 x=pd.to_numeric(pd.Series(values),errors="coerce").dropna().to_numpy();x=x[np.isfinite(x)&(x>0)]
 if not len(x):return pd.DataFrame(columns=["size_lower","size_upper","count","number_fraction_pct","cumulative_pct"])
 counts,e=np.histogram(x,bins=bins);f=counts/max(counts.sum(),1)*100
 return pd.DataFrame({"size_lower":e[:-1],"size_upper":e[1:],"count":counts,"number_fraction_pct":f,"cumulative_pct":np.cumsum(f)})
def residence_time_distribution(times,bins=30,weights=None):
 t=pd.to_numeric(pd.Series(times),errors="coerce").dropna().to_numpy()
 if not len(t):return pd.DataFrame()
 w=None if weights is None else pd.to_numeric(pd.Series(weights),errors="coerce").fillna(0).to_numpy()[:len(t)]
 counts,e=np.histogram(t,bins=bins,weights=w);f=counts/counts.sum()*100 if counts.sum() else np.zeros(len(counts))
 return pd.DataFrame({"time_lower":e[:-1],"time_upper":e[1:],"count":counts,"fraction_pct":f,"cumulative_pct":np.cumsum(f)})
def mixing_metrics(values):
 x=pd.to_numeric(pd.Series(values),errors="coerce").dropna().to_numpy()
 if not len(x):return {"samples":0,"mean":np.nan,"std":np.nan,"cv_pct":np.nan}
 m=float(x.mean());s=float(x.std(ddof=1)) if len(x)>1 else 0.
 return {"samples":len(x),"mean":m,"std":s,"cv_pct":abs(s/m)*100 if m else np.nan}
def contact_metrics(df,a,b):
 degree=pd.concat([df[a].dropna(),df[b].dropna()]).value_counts()
 return {"contacts":int(min(df[a].count(),df[b].count())),"unique_particles":int(degree.size),"mean_coordination":float(degree.mean()) if len(degree) else np.nan,"max_coordination":int(degree.max()) if len(degree) else 0}
def compare_series(left,right,column):
 if column not in left or column not in right:raise KeyError(column)
 lx,rx=time_column(left),time_column(right)
 a=left[[lx,column]].dropna() if lx else pd.DataFrame({"x":np.arange(len(left)),column:left[column]})
 b=right[[rx,column]].dropna() if rx else pd.DataFrame({"x":np.arange(len(right)),column:right[column]})
 a.columns=["x","reference"];b.columns=["x","comparison"]
 m=pd.merge_asof(a.sort_values("x"),b.sort_values("x"),on="x",direction="nearest");m["difference"]=m.comparison-m.reference
 m["difference_pct"]=np.where(m.reference!=0,m.difference/m.reference*100,np.nan);return m
