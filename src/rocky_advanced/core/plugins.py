"""Discoverable extension registry for optional simulation analysis tools."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import entry_points
import re
from typing import Any, Callable

import pandas as pd


Availability = Callable[[pd.DataFrame | None], tuple[bool, str] | bool]
WidgetFactory = Callable[[Any], Any]
DatasetBinder = Callable[[Any, pd.DataFrame | None], None]


@dataclass(frozen=True)
class AnalysisToolSpec:
    """Description of one optional GUI analysis tool.

    Third-party packages expose a factory returning this specification via
    the 'rocky_advanced.analysis_tools' Python entry-point group.
    """

    plugin_id: str
    title: str
    description: str
    create_widget: WidgetFactory
    set_dataset: DatasetBinder
    category: str = "General"
    availability: Availability | None = None


class PluginRegistrationError(ValueError):
    """Raised when an analysis extension is invalid or duplicates an ID."""


class AnalysisToolRegistry:
    """Ordered registry for built-in and third-party analysis extensions."""

    ENTRY_POINT_GROUP = "rocky_advanced.analysis_tools"

    def __init__(self) -> None:
        self._tools: dict[str, AnalysisToolSpec] = {}
        self.discovery_errors: list[str] = []

    def register(self, spec: AnalysisToolSpec) -> None:
        if not isinstance(spec, AnalysisToolSpec):
            raise PluginRegistrationError("Plugin must provide an AnalysisToolSpec")
        if not re.fullmatch(r"[a-z][a-z0-9_.-]{1,63}", spec.plugin_id):
            raise PluginRegistrationError(
                "Plugin ID must start with a lowercase letter and contain only "
                "lowercase letters, digits, dot, underscore or hyphen"
            )
        if not spec.title.strip():
            raise PluginRegistrationError("Plugin title cannot be empty")
        if not spec.description.strip():
            raise PluginRegistrationError("Plugin description cannot be empty")
        if not callable(spec.create_widget) or not callable(spec.set_dataset):
            raise PluginRegistrationError(
                "Plugin must provide callable create_widget and set_dataset functions"
            )
        if spec.availability is not None and not callable(spec.availability):
            raise PluginRegistrationError("Plugin availability must be callable")
        if spec.plugin_id in self._tools:
            raise PluginRegistrationError(f"Duplicate analysis plugin ID: {spec.plugin_id}")
        self._tools[spec.plugin_id] = spec

    def get(self, plugin_id: str) -> AnalysisToolSpec:
        return self._tools[plugin_id]

    def tools(self) -> tuple[AnalysisToolSpec, ...]:
        return tuple(self._tools.values())

    def availability(
        self, spec: AnalysisToolSpec, frame: pd.DataFrame | None
    ) -> tuple[bool, str]:
        if spec.availability is None:
            return True, ""
        try:
            result = spec.availability(frame)
            if isinstance(result, tuple) and len(result) == 2:
                return bool(result[0]), str(result[1])
            return bool(result), ""
        except Exception as exc:
            return False, f"Availability check failed: {exc}"

    def discover_entry_points(self, group: str | None = None) -> list[str]:
        """Load extension factories; a failing third-party plugin never blocks startup."""
        group_name = group or self.ENTRY_POINT_GROUP
        loaded: list[str] = []
        self.discovery_errors = []
        try:
            discovered = entry_points()
            matches = (
                discovered.select(group=group_name)
                if hasattr(discovered, "select")
                else discovered.get(group_name, [])
            )
        except Exception as exc:
            self.discovery_errors.append(f"Could not enumerate {group_name}: {exc}")
            return loaded

        for entry_point in matches:
            try:
                exported = entry_point.load()
                spec = exported() if callable(exported) and not isinstance(exported, AnalysisToolSpec) else exported
                self.register(spec)
                loaded.append(spec.plugin_id)
            except Exception as exc:
                self.discovery_errors.append(
                    f"{getattr(entry_point, 'name', '<unnamed>')}: {exc}"
                )
        return loaded


def has_numeric_fields(
    frame: pd.DataFrame | None, minimum: int = 1
) -> tuple[bool, str]:
    """Generic availability check used by tools that allow user field mapping."""
    if frame is None:
        return False, "Загрузите набор данных."
    count = len(frame.select_dtypes(include="number").columns)
    if count < minimum:
        return False, f"Для этого инструмента нужно не менее {minimum} числовых полей; найдено {count}."
    return True, f"Доступно числовых полей: {count}."
