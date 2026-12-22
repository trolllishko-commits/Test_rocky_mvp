from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from rocky_advanced.core.io import (
    ImportCancelled,
    load_export_folder,
    read_table,
)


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
                        tables[name] = frame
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
            datasets = []
            for name, frame in tables.items():
                if self.folder_mode:
                    datasets.append({
                        "name": name,
                        "frame": frame,
                        "source": sources.get(name, ""),
                        "source_kind": "rocky_export",
                        "source_path": root,
                        "source_key": name,
                    })
                else:
                    datasets.append({
                        "name": name,
                        "frame": frame,
                        "source": sources.get(name, ""),
                        "source_kind": "file",
                        "source_path": sources.get(name, ""),
                        "source_key": "",
                    })
            self.signals.finished.emit({
                "datasets": datasets,
                "manifest": manifest,
            })
        except ImportCancelled:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.failed.emit(str(exc))
