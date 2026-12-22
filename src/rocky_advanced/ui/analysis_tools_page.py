from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from rocky_advanced.core.plugins import (
    AnalysisToolRegistry,
    AnalysisToolSpec,
    has_numeric_fields,
)
from rocky_advanced.ui.analysis_pages import ParticleAnalysisPage, VibrationAnalysisPage
from rocky_advanced.ui.contact_analysis_page import ContactAnalysisPage
from rocky_advanced.ui.flow_analysis_page import FlowAnalysisPage
from rocky_advanced.ui.granulometry_page import GranulometryPage
from rocky_advanced.ui.distribution_page import DistributionPage
from rocky_advanced.ui.signal_analysis_page import SignalAnalysisPage
from rocky_advanced.ui.spatial_selection_page import SpatialSelectionPage


def _register_builtin_tools(registry: AnalysisToolRegistry) -> None:
    """Register optional built-ins; the host workspace does not depend on them."""
    registry.register(AnalysisToolSpec(
        plugin_id="spatial-selection",
        title="Пространственная выборка",
        description="Выбор точек по геометрической области: box, sphere, cylinder или plane.",
        category="General",
        create_widget=lambda parent: SpatialSelectionPage(parent),
        set_dataset=lambda widget, frame: widget.set_frame(frame),
        availability=lambda frame: has_numeric_fields(frame, 3),
    ))
    registry.register(AnalysisToolSpec(
        plugin_id="numeric-distribution",
        title="Распределение числового поля",
        description="Общая гистограмма любого числового поля, включая отрицательные значения, с необязательным взвешиванием.",
        category="General",
        create_widget=lambda parent: DistributionPage(parent),
        set_dataset=lambda widget, frame: widget.set_frame(frame),
        availability=lambda frame: has_numeric_fields(frame, 1),
    ))
    registry.register(AnalysisToolSpec(
        plugin_id="particle-size-distribution",
        title="Гранулометрия частиц",
        description="Распределение размеров частиц по числу или по выбранному весовому полю.",
        category="Rocky DEM",
        create_widget=lambda parent: GranulometryPage(parent),
        set_dataset=lambda widget, frame: widget.set_frame(frame),
        availability=lambda frame: has_numeric_fields(frame, 1),
    ))
    registry.register(AnalysisToolSpec(
        plugin_id="time-series-analysis",
        title="Анализ временного ряда",
        description="Универсальная статистика сигнала и FFT для любого числового поля; проверяет равномерность временной дискретизации.",
        category="General",
        create_widget=lambda parent: SignalAnalysisPage(parent),
        set_dataset=lambda widget, frame: widget.set_frame(frame),
        availability=lambda frame: has_numeric_fields(frame, 2),
    ))
    registry.register(AnalysisToolSpec(
        plugin_id="vibration-analysis",
        title="Вибрационный анализ",
        description="Инженерный анализ перемещения с явным выбором единиц времени и длины; расчёт частоты, амплитуды и показателей вибрации.",
        category="Engineering",
        create_widget=lambda parent: VibrationAnalysisPage(parent),
        set_dataset=lambda widget, frame: widget.set_dataset(frame),
        availability=lambda frame: has_numeric_fields(frame, 2),
    ))
    registry.register(AnalysisToolSpec(
        plugin_id="particle-history",
        title="История частиц",
        description="Траектории и производные скорости; требуется устойчивый ID объекта и координатные snapshots.",
        category="Rocky DEM",
        create_widget=lambda parent: ParticleAnalysisPage(parent),
        set_dataset=lambda widget, frame: widget.set_dataset(frame),
        availability=lambda frame: has_numeric_fields(frame, 3),
    ))
    registry.register(AnalysisToolSpec(
        plugin_id="contact-statistics",
        title="Статистика контактов",
        description="Анализ контактных пар и доступных полей силы/перекрытия. Контактные данные должны быть сохранены источником.",
        category="Rocky DEM",
        create_widget=lambda parent: ContactAnalysisPage(parent),
        set_dataset=lambda widget, frame: widget.set_dataset(frame),
        availability=lambda frame: (
            (False, "Загрузите таблицу контактных записей.")
            if frame is None or len(frame.columns) < 2 else
            (True, f"Доступно полей: {len(frame.columns)}.")
        ),
    ))
    registry.register(AnalysisToolSpec(
        plugin_id="region-time-flow",
        title="Пересечение областей и RTD",
        description="Поток через контрольные сечения и время пребывания при наличии идентификатора и траекторий.",
        category="Rocky DEM",
        create_widget=lambda parent: FlowAnalysisPage(parent),
        set_dataset=lambda widget, frame: widget.set_dataset(frame),
        availability=lambda frame: has_numeric_fields(frame, 3),
    ))


class AnalysisToolsPage(QWidget):
    """Plugin-host page for optional, independently registered analyses."""

    BUILTIN_TOOL_IDS = {
        "spatial-selection", "numeric-distribution", "particle-size-distribution",
        "time-series-analysis", "vibration-analysis", "particle-history",
        "contact-statistics", "region-time-flow",
    }

    def __init__(self, parent=None, *, include_builtins: bool = True):
        super().__init__(parent)
        self.registry = AnalysisToolRegistry()
        _register_builtin_tools(self.registry)
        external = self.registry.discover_entry_points()

        root = QVBoxLayout(self)
        note = QLabel(
            "Дополнительные инструменты подключаются как расширения и работают "
            "с активным набором данных. Они не изменяют исходную таблицу. "
            "Недостающие поля и требования к источнику отображаются на вкладке инструмента."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(note)

        self.extension_status = QLabel()
        self.extension_status.setWordWrap(True)
        self.extension_status.setStyleSheet("color:#94a3b8;padding:3px")
        root.addWidget(self.extension_status)

        self.tabs = QTabWidget()
        self.widgets: dict[str, QWidget] = {}
        self.tab_indexes: dict[str, int] = {}
        for spec in self.registry.tools():
            if not include_builtins and spec.plugin_id in self.BUILTIN_TOOL_IDS:
                continue
            try:
                widget = spec.create_widget(self)
                tab_label = f"{spec.category} · {spec.title}" if spec.category else spec.title
                index = self.tabs.addTab(widget, tab_label)
                self.widgets[spec.plugin_id] = widget
                self.tab_indexes[spec.plugin_id] = index
                self.tabs.setTabToolTip(index, f"{spec.category}\n{spec.description}")
            except Exception as exc:
                self.registry.discovery_errors.append(
                    f"{spec.plugin_id}: GUI initialization failed: {exc}"
                )
        root.addWidget(self.tabs, 1)
        self._update_extension_status(external)

    def _update_extension_status(self, external: list[str] | None = None) -> None:
        external_count = len(external or [])
        message = (
            f"Доступно инструментов: {len(self.widgets)}; "
            f"внешних расширений: {external_count}."
        )
        if self.registry.discovery_errors:
            message += (
                f" Ошибок загрузки расширений: {len(self.registry.discovery_errors)}."
            )
        self.extension_status.setText(message)
        if self.registry.discovery_errors:
            self.extension_status.setToolTip(
                "\n".join(self.registry.discovery_errors)
            )

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        for spec in self.registry.tools():
            widget = self.widgets.get(spec.plugin_id)
            index = self.tab_indexes.get(spec.plugin_id)
            if widget is None or index is None:
                continue
            try:
                spec.set_dataset(widget, frame)
                available, reason = self.registry.availability(spec, frame)
            except Exception as exc:
                available, reason = False, f"Ошибка подключения набора: {exc}"
            self.tabs.setTabEnabled(index, available)
            suffix = "" if available else " (нет данных)"
            tab_label = f"{spec.category} · {spec.title}" if spec.category else spec.title
            self.tabs.setTabText(index, tab_label + suffix)
            self.tabs.setTabToolTip(
                index,
                spec.description + (f"\n\n{reason}" if reason else ""),
            )
