from __future__ import annotations

from pathlib import Path
import json
from threading import Event
from typing import Callable

import pandas as pd

SUPPORTED = {".csv", ".xlsx", ".xls", ".parquet", ".feather"}
SUPPORTED_IMPORT = SUPPORTED | {".stl"}
DEFAULT_CHUNK_SIZE = 250_000


class ImportCancelled(Exception):
    """Raised when a user cancels a chunk-aware data import."""


def _check_cancel(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ImportCancelled("Импорт отменён пользователем.")


def _progress(callback: Callable[[str], None] | None, message: str) -> None:
    if callback is not None:
        callback(message)


def read_table(
    path,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str], None] | None = None,
    chunksize: int = DEFAULT_CHUNK_SIZE,
):
    """Read a supported table.

    CSV and Parquet inputs are consumed in bounded chunks so that a worker
    thread can report progress and check a cancellation request. The final
    DataFrame is still materialized in memory; this is not a lazy reader.
    XLSX/XLS and Feather currently use their standard full-read paths.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}")
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    _check_cancel(cancel_event)
    _progress(progress_callback, f"Открытие {p.name}…")

    if ext == ".csv":
        chunks = []
        rows = 0
        reader = pd.read_csv(p, chunksize=chunksize)
        for chunk in reader:
            _check_cancel(cancel_event)
            chunks.append(chunk)
            rows += len(chunk)
            _progress(progress_callback, f"{p.name}: прочитано {rows:,} строк")
        _check_cancel(cancel_event)
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True, copy=False)

    if ext == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(p)
        chunks = []
        rows = 0
        for batch in parquet.iter_batches(batch_size=chunksize):
            _check_cancel(cancel_event)
            chunk = batch.to_pandas()
            chunks.append(chunk)
            rows += len(chunk)
            _progress(progress_callback, f"{p.name}: прочитано {rows:,} строк")
        _check_cancel(cancel_event)
        if not chunks:
            return pd.DataFrame(columns=parquet.schema.names)
        return pd.concat(chunks, ignore_index=True, copy=False)

    if ext in {".xlsx", ".xls"}:
        frame = pd.read_excel(p)
    else:
        frame = pd.read_feather(p)
    _check_cancel(cancel_event)
    _progress(progress_callback, f"{p.name}: загружено {len(frame):,} строк")
    return frame


def load_export_folder(
    folder,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str], None] | None = None,
):
    """Load tabular files from a Rocky bridge export, including subfolders."""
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
    files = [
        path for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED
        and path.name.lower() != "manifest.json"
    ]

    for index, path in enumerate(files, start=1):
        _check_cancel(cancel_event)
        relative = path.relative_to(root)
        key = str(relative.with_suffix("")).replace("\\", "/")
        _progress(
            progress_callback,
            f"Файл {index}/{len(files)}: {relative}",
        )
        try:
            frame = read_table(
                path,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )
            if key in tables:
                warnings.append(f"Duplicate dataset key skipped: {key}")
                continue
            tables[key] = frame
        except ImportCancelled:
            raise
        except Exception as exc:
            warnings.append(f"{relative}: {exc}")

    _check_cancel(cancel_event)
    if not tables:
        raise ValueError("No readable data tables found in export folder")
    return tables, manifest
