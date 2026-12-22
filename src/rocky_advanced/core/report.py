"""Deterministic Excel report export."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

def export_analysis_workbook(path: str | Path, tables: dict[str,pd.DataFrame], metadata: dict | None = None) -> Path:
    target=Path(path)
    if target.suffix.lower()!=".xlsx": raise ValueError("Report path must end in .xlsx")
    target.parent.mkdir(parents=True,exist_ok=True)
    with pd.ExcelWriter(target,engine="openpyxl") as writer:
        info=pd.DataFrame([{"key":str(k),"value":str(v)} for k,v in (metadata or {}).items()])
        info.to_excel(writer,sheet_name="Metadata",index=False)
        for name,frame in tables.items():
            safe="".join(ch for ch in str(name) if ch not in r'[]:*?/\\')[:31] or "Data"
            frame.to_excel(writer,sheet_name=safe,index=False)
    return target
