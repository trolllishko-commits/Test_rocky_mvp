from pathlib import Path
import json
import pandas as pd

SUPPORTED = {".csv", ".xlsx", ".xls", ".parquet", ".feather"}


def read_table(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}")
    if ext == ".csv":
        return pd.read_csv(p)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    if ext == ".parquet":
        return pd.read_parquet(p)
    return pd.read_feather(p)


def load_export_folder(folder):
    """Load tables from a Rocky bridge export, including structured subfolders."""
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    manifest_path = root / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    tables = {}
    warnings = manifest.setdefault("warnings", [])

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        # The manifest is the source of export metadata, not an input table.
        if path.name.lower() == "manifest.json":
            continue
        key = str(path.relative_to(root).with_suffix("")).replace("\\", "/")
        try:
            frame = read_table(path)
            if key in tables:
                warnings.append(f"Duplicate dataset key skipped: {key}")
                continue
            tables[key] = frame
        except Exception as exc:
            warnings.append(f"{path.relative_to(root)}: {exc}")

    if not tables:
        raise ValueError("No readable data tables found in export folder")
    return tables, manifest
