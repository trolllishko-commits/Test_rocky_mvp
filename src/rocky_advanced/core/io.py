from pathlib import Path
import json
import pandas as pd
SUPPORTED={".csv",".xlsx",".xls",".parquet",".feather"}
def read_table(path):
 p=Path(path);e=p.suffix.lower()
 if e not in SUPPORTED:raise ValueError(f"Unsupported file type: {e}")
 if e==".csv":return pd.read_csv(p)
 if e in {".xlsx",".xls"}:return pd.read_excel(p)
 if e==".parquet":return pd.read_parquet(p)
 return pd.read_feather(p)
def load_export_folder(folder):
 root=Path(folder);mp=root/"manifest.json";manifest=json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {};tables={}
 for p in sorted(root.glob("*.csv")):
  try:tables[p.stem]=pd.read_csv(p)
  except Exception as exc:manifest.setdefault("warnings",[]).append(f"{p.name}: {exc}")
 if not tables:raise ValueError("No readable CSV tables found")
 return tables,manifest
