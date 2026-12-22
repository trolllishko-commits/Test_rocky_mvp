from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from rocky_advanced.core.demo_data import create_demo_datasets
from rocky_advanced.core.io import (
    ImportCancelled,
    load_export_folder,
    read_table,
)
from rocky_advanced.core.mesh_io import read_stl


class WorkspaceLoadSignals(QObject):
    progress = Signal(str)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()


class WorkspaceLoadWorker(QRunnable):
    """Restore a workspace by loading source files/folders outside the GUI thread."""

    def __init__(self, *, datasets: list[dict]):
        super().__init__()
        self.descriptors = [dict(item) for item in datasets]
        self.cancel_event = Event()
        self.signals = WorkspaceLoadSignals()
        self.setAutoDelete(True)

    def cancel(self) -> None:
        self.cancel_event.set()

    def _check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise ImportCancelled("Восстановление рабочего сеанса отменено.")

    @Slot()
    def run(self) -> None:
        try:
            loaded: list[dict] = []
            warnings: list[str] = []
            rocky_groups: dict[str, list[dict]] = defaultdict(list)
            demo_datasets: dict[str, object] | None = None

            for descriptor in self.descriptors:
                self._check_cancel()
                kind = str(descriptor.get("source_kind", "file"))
                source_path = str(descriptor.get("source_path", ""))
                if kind == "file":
                    path = Path(source_path)
                    if not path.is_file():
                        warnings.append(
                            f"{descriptor.get('name', path.name)}: source file not found: {path}"
                        )
                        continue
                    try:
                        frame = read_table(
                            path,
                            cancel_event=self.cancel_event,
                            progress_callback=self.signals.progress.emit,
                        )
                        loaded.append({
                            **descriptor,
                            "frame": frame,
                            "source": str(path),
                        })
                    except ImportCancelled:
                        raise
                    except Exception as exc:
                        warnings.append(f"{path}: {exc}")
                elif kind == "stl_mesh":
                    path = Path(source_path)
                    if not path.is_file():
                        warnings.append(
                            f"{descriptor.get('name', path.name)}: STL source file not found: {path}"
                        )
                        continue
                    try:
                        self.signals.progress.emit(f"Восстановление STL-геометрии: {path.name}")
                        vertices, faces = read_stl(path)
                        frame = pd.DataFrame(vertices, columns=["x", "y", "z"])
                        frame.insert(0, "vertex_id", np.arange(len(frame), dtype=np.int64))
                        frame["triangle_id"] = np.arange(len(frame), dtype=np.int64) // 3
                        frame["vertex_in_triangle"] = np.arange(len(frame), dtype=np.int8) % 3
                        loaded.append({
                            **descriptor,
                            "frame": frame,
                            "geometry": {
                                "kind": "stl",
                                "vertices": vertices,
                                "faces": faces,
                                "units": "unspecified",
                            },
                            "source": str(path),
                        })
                    except Exception as exc:
                        warnings.append(f"{path}: {exc}")
                elif kind == "demo":
                    if demo_datasets is None:
                        demo_datasets = create_demo_datasets()
                    key = str(descriptor.get("source_key", ""))
                    if key not in demo_datasets:
                        warnings.append(
                            f"{descriptor.get('name', key)}: unknown demonstration dataset key '{key}'"
                        )
                        continue
                    loaded.append({
                        **descriptor,
                        "frame": demo_datasets[key],
                        "source": "Built-in demonstration data",
                    })
                elif kind == "rocky_export":
                    if not Path(source_path).is_dir():
                        warnings.append(
                            f"{descriptor.get('name', source_path)}: Rocky export folder not found: {source_path}"
                        )
                        continue
                    rocky_groups[source_path].append(descriptor)
                else:
                    warnings.append(
                        f"{descriptor.get('name', 'Dataset')}: unsupported workspace source kind '{kind}'"
                    )

            manifests = []
            for group_index, (folder, descriptors) in enumerate(rocky_groups.items(), start=1):
                self._check_cancel()
                self.signals.progress.emit(
                    f"Восстановление Rocky-папки {group_index}/{len(rocky_groups)}: {folder}"
                )
                try:
                    tables, manifest = load_export_folder(
                        folder,
                        cancel_event=self.cancel_event,
                        progress_callback=self.signals.progress.emit,
                    )
                    manifests.append(manifest)
                    for descriptor in descriptors:
                        self._check_cancel()
                        key = str(descriptor.get("source_key", ""))
                        if key not in tables:
                            warnings.append(
                                f"{descriptor.get('name', key)}: dataset key '{key}' not found in {folder}"
                            )
                            continue
                        frame = tables[key]
                        step = descriptor.get("time_step_index")
                        if step is not None and "_time_step_index" not in frame.columns:
                            frame = frame.copy()
                            frame["_time_step_index"] = int(step)
                        loaded.append({
                            **descriptor,
                            "frame": frame,
                            "source": str(Path(folder) / key),
                        })
                except ImportCancelled:
                    raise
                except Exception as exc:
                    warnings.append(f"{folder}: {exc}")

            self._check_cancel()
            if not loaded:
                raise ValueError(
                    "Не удалось восстановить ни одного набора данных.\n"
                    + "\n".join(warnings[:20])
                )
            self.signals.finished.emit({
                "datasets": loaded,
                "warnings": warnings,
                "manifests": manifests,
            })
        except ImportCancelled:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.failed.emit(str(exc))
