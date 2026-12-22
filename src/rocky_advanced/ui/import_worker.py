from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from rocky_advanced.core.io import (
    ImportCancelled,
    load_export_folder,
    read_table,
)
from rocky_advanced.core.mesh_io import read_stl
from rocky_advanced.core.run_workspace import describe_rocky_export_tables


class ImportSignals(QObject):
    progress = Signal(str)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()


class ImportWorker(QRunnable):
    """Load one or more datasets away from the GUI thread."""

    def __init__(self, *, paths: list[str], folder_mode: bool = False):
        super().__init__()
        self.paths = [str(path) for path in paths]
        self.folder_mode = bool(folder_mode)
        self.cancel_event = Event()
        self.signals = ImportSignals()
        self.setAutoDelete(True)

    def cancel(self) -> None:
        self.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if not self.paths:
                raise ValueError("Не выбраны файлы для импорта.")

            if self.folder_mode:
                root = self.paths[0]
                tables, manifest = load_export_folder(
                    root,
                    cancel_event=self.cancel_event,
                    progress_callback=self.signals.progress.emit,
                )
                sources = {
                    name: str(Path(root) / name)
                    for name in tables
                }
                exported_datasets = describe_rocky_export_tables(tables, manifest, root)
            else:
                tables = {}
                sources = {}
                warnings = []
                for index, path in enumerate(self.paths, start=1):
                    if self.cancel_event.is_set():
                        raise ImportCancelled("Импорт отменён пользователем.")
                    file_path = Path(path)
                    self.signals.progress.emit(
                        f"Файл {index}/{len(self.paths)}: {file_path.name}"
                    )
                    try:
                        geometry = None
                        if file_path.suffix.lower() == ".stl":
                            self.signals.progress.emit(f"Чтение STL-геометрии: {file_path.name}")
                            vertices, faces = read_stl(file_path)
                            frame = pd.DataFrame(vertices, columns=["x", "y", "z"])
                            frame.insert(0, "vertex_id", np.arange(len(frame), dtype=np.int64))
                            frame["triangle_id"] = np.arange(len(frame), dtype=np.int64) // 3
                            frame["vertex_in_triangle"] = np.arange(len(frame), dtype=np.int8) % 3
                            geometry = {
                                "kind": "stl",
                                "vertices": vertices,
                                "faces": faces,
                                "units": "unspecified",
                            }
                        else:
                            frame = read_table(
                                file_path,
                                cancel_event=self.cancel_event,
                                progress_callback=self.signals.progress.emit,
                            )
                        name = file_path.stem
                        counter = 2
                        while name in tables:
                            name = f"{file_path.stem} ({counter})"
                            counter += 1
                        tables[name] = {
                            "frame": frame,
                            "geometry": geometry,
                            "source_path": str(file_path),
                        }
                        sources[name] = str(file_path)
                    except ImportCancelled:
                        raise
                    except Exception as exc:
                        warnings.append(f"{file_path.name}: {exc}")
                manifest = {"warnings": warnings}

            if self.cancel_event.is_set():
                raise ImportCancelled("Импорт отменён пользователем.")
            if not tables:
                details = "\n".join(manifest.get("warnings", []))
                raise ValueError(
                    "Не удалось импортировать ни одного набора данных."
                    + (f"\n{details}" if details else "")
                )
            if self.folder_mode:
                datasets = exported_datasets
            else:
                datasets = []
                for name, item in tables.items():
                    frame = item["frame"] if isinstance(item, dict) and "frame" in item else item
                    geometry = item.get("geometry") if isinstance(item, dict) else None
                    source_path = sources.get(name, "")
                    columns = {str(column).strip().lower() for column in frame.columns}
                    particle_like = (
                        {"x", "y", "z"}.issubset(columns)
                        and bool(columns.intersection({"particle_id", "particle id", "id"}))
                        and bool(columns.intersection({"time", "time_s", "time (s)", "simulation time", "t"}))
                    )
                    entity = "Geometry" if geometry is not None else "Particles" if particle_like else "Study"
                    datasets.append({
                        "name": name, "frame": frame, "geometry": geometry,
                        "source": source_path,
                        "source_kind": "stl_mesh" if geometry is not None else "file",
                        "source_path": source_path, "source_key": "",
                        "run_id": f"file:{source_path}",
                        "run_title": Path(source_path).name or name,
                        "entity": entity,
                        "data_kind": "particle_snapshots" if particle_like else "geometry" if geometry is not None else "table",
                    })
            self.signals.finished.emit({
                "datasets": datasets,
                "manifest": manifest,
            })
        except ImportCancelled:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.failed.emit(str(exc))
