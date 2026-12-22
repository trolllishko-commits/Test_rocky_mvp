from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, QThreadPool, QByteArray
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QDockWidget,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QProgressDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableView,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rocky_advanced.core.analysis import numeric_summary, time_column
from rocky_advanced.core.run_workspace import (
    combine_curve_datasets, combine_snapshot_datasets, dataset_display_name,
)
from rocky_advanced.core.profiling import dataset_profile_summary, profile_frame
from rocky_advanced.core.io import SUPPORTED, SUPPORTED_IMPORT, load_export_folder, read_table
from rocky_advanced.core.pipeline import DataPipeline, FilterExpressionError, filter_frame, evaluate_expression
from rocky_advanced.core.demo_data import create_demo_datasets
from rocky_advanced.core.workspace_session import save_workspace_session, load_workspace_session
from rocky_advanced.core.export_presets import export_with_preset
from rocky_advanced.ui.analysis_tools_page import AnalysisToolsPage
from rocky_advanced.ui.analysis_pages import ParticleAnalysisPage, VibrationAnalysisPage
from rocky_advanced.ui.contact_analysis_page import ContactAnalysisPage
from rocky_advanced.ui.flow_analysis_page import FlowAnalysisPage
from rocky_advanced.ui.distribution_page import DistributionPage
from rocky_advanced.ui.granulometry_page import GranulometryPage
from rocky_advanced.ui.signal_analysis_page import SignalAnalysisPage
from rocky_advanced.ui.spatial_selection_page import SpatialSelectionPage
from rocky_advanced.ui.boundary_interaction_page import BoundaryInteractionPage
from rocky_advanced.ui.export_dialog import ExportDialog
from rocky_advanced.ui.data_model import DataFrameTableModel
from rocky_advanced.ui.plot_page import PlotPage
from rocky_advanced.ui.spatial_view import SpatialView
from rocky_advanced.ui.import_worker import ImportWorker
from rocky_advanced.ui.workspace_worker import WorkspaceLoadWorker


STYLE = """
QMainWindow,QWidget {
    background:#101827; color:#e5e7eb; font-family:Segoe UI; font-size:10pt;
}
QDockWidget::title {
    background:#1b293d; padding:7px; border:1px solid #29384d;
}
QTabWidget::pane { border:1px solid #29384d; }
QTabBar::tab {
    background:#1b293d; padding:8px 14px; margin-right:2px;
}
QTabBar::tab:selected { background:#2563eb; color:white; }
QPushButton {
    background:#24344b; border:1px solid #40536d; border-radius:5px;
    padding:6px 10px;
}
QPushButton:hover { background:#314968; }
QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit,QTreeWidget,QTableView,QTableWidget {
    background:#172438; border:1px solid #35465e; padding:4px;
}
QHeaderView::section { background:#26374d; padding:5px; border:0; }
QFrame#metric {
    background:#19283c; border:1px solid #30445e; border-radius:7px;
}
QToolBar { background:#172438; border:0; spacing:6px; padding:4px; }
QSlider::groove:horizontal { height:5px; background:#35465e; }
QSlider::handle:horizontal {
    background:#60a5fa; width:13px; margin:-5px 0; border-radius:6px;
}
"""


class OverviewPage(QWidget):
    """Simulation dashboard with explicit handling of unavailable metadata."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None
        root = QVBoxLayout(self)
        self.cards = QHBoxLayout()
        self.card_titles = []
        self.values = []
        for title in ("Записей", "Частиц с ID", "Шагов времени", "Диапазон времени"):
            card = QFrame()
            card.setObjectName("metric")
            card_layout = QVBoxLayout(card)
            label = QLabel(title)
            label.setStyleSheet("color:#94a3b8")
            value = QLabel("—")
            value.setStyleSheet("font-size:20pt;font-weight:650")
            card_layout.addWidget(label)
            card_layout.addWidget(value)
            self.cards.addWidget(card)
            self.card_titles.append(label)
            self.values.append(value)
        root.addLayout(self.cards)

        self.summary = QLabel("Откройте расчёт или импортируйте набор данных.")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("font-size:11pt;padding:8px")
        root.addWidget(self.summary)

        self.count_plot = pg.PlotWidget()
        self.count_plot.setBackground("#111827")
        self.count_plot.showGrid(x=True, y=True, alpha=0.25)
        self.count_plot.setMinimumHeight(190)
        self.count_plot.setTitle("Particles Count — ожидаются ID частиц и поле времени")
        root.addWidget(self.count_plot, 1)

        self.diagnostics = QLabel(
            "Диагностика: для проверки выхода частиц за домен нужны границы расчётной области; "
            "для выявления аномальных скоростей нужен заданный пользователем порог."
        )
        self.diagnostics.setWordWrap(True)
        self.diagnostics.setStyleSheet("color:#fbbf24;padding:8px;background:#282c35;border-radius:6px")
        root.addWidget(self.diagnostics)

        self.fields = QTableView()
        self.model = DataFrameTableModel()
        self.fields.setModel(self.model)
        root.addWidget(QLabel("Профиль полей набора данных"), 0)
        root.addWidget(self.fields, 1)

    @staticmethod
    def _find_column(frame: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
        lookup = {str(column).strip().lower(): str(column) for column in frame.columns}
        for alias in aliases:
            if alias in lookup:
                return lookup[alias]
        return None

    @staticmethod
    def _display_meta(value) -> str:
        if isinstance(value, (list, tuple, set)):
            return ", ".join(str(item) for item in list(value)[:8])
        if isinstance(value, dict):
            return ", ".join(f"{key}: {val}" for key, val in list(value.items())[:8])
        return str(value)

    def set_frame(
        self,
        frame: pd.DataFrame | None,
        name: str = "",
        descriptor: dict | None = None,
        manifest: dict | None = None,
    ) -> None:
        self.frame = frame
        if frame is None:
            for value in self.values:
                value.setText("—")
            self.summary.setText("Откройте расчёт или импортируйте набор данных.")
            self.diagnostics.setText("Диагностика недоступна: набор данных не выбран.")
            self.count_plot.clear()
            self.model.set_frame(None)
            return

        descriptor = descriptor or {}
        manifest = manifest or {}
        profile = dataset_profile_summary(frame)
        id_column = self._find_column(
            frame, ("particle_id", "particle id", "particleid", "particle id 1")
        )
        time_name = time_column(frame)
        time_values = (
            pd.to_numeric(frame[time_name], errors="coerce").dropna()
            if time_name and time_name in frame.columns else pd.Series(dtype=float)
        )
        unique_times = time_values.nunique()
        unique_particles = frame[id_column].nunique(dropna=True) if id_column else None

        self.values[0].setText(f"{len(frame):,}")
        self.values[1].setText(f"{unique_particles:,}" if unique_particles is not None else "—")
        self.values[2].setText(f"{unique_times:,}" if time_name else "—")
        self.values[3].setText(
            f"{time_values.min():.5g} … {time_values.max():.5g}" if len(time_values) else "—"
        )
        self.card_titles[3].setText(
            f"Диапазон по {time_name} (исходные единицы)" if time_name
            else "Временной диапазон (нет поля)"
        )

        self.count_plot.clear()
        if time_name and id_column:
            counts = (
                frame[[time_name, id_column]]
                .assign(_time=lambda data: pd.to_numeric(data[time_name], errors="coerce"))
                .dropna(subset=["_time", id_column])
                .groupby("_time", sort=True)[id_column]
                .nunique()
            )
            self.count_plot.setTitle("Particles Count")
            self.count_plot.setLabel("bottom", f"{time_name} (исходные единицы)")
            self.count_plot.setLabel("left", "Уникальные ID частиц")
            if len(counts):
                x = counts.index.to_numpy(dtype=float)
                y = counts.to_numpy(dtype=float)
                if len(x) > 5000:
                    take = np.linspace(0, len(x) - 1, 5000, dtype=int)
                    x, y = x[take], y[take]
                curve = self.count_plot.plot(x, y, pen=pg.mkPen("#60a5fa", width=2))
                curve.setDownsampling(auto=True, method="peak")
                curve.setClipToView(True)
        elif time_name:
            counts = pd.to_numeric(frame[time_name], errors="coerce").value_counts().sort_index()
            self.count_plot.setTitle("Количество записей по времени (ID частиц не найден)")
            self.count_plot.setLabel("bottom", f"{time_name} (исходные единицы)")
            self.count_plot.setLabel("left", "Записей")
            if len(counts):
                x = counts.index.to_numpy(dtype=float)
                y = counts.to_numpy(dtype=float)
                if len(x) > 5000:
                    take = np.linspace(0, len(x) - 1, 5000, dtype=int)
                    x, y = x[take], y[take]
                self.count_plot.plot(x, y, pen=pg.mkPen("#60a5fa", width=2))
        else:
            self.count_plot.setTitle("Particles Count — нет подтверждённой временной оси")

        metadata = []
        for key, label in (
            ("study_name", "Study"), ("study", "Study"),
            ("rocky_version", "Версия Rocky"), ("version", "Версия"),
            ("completion_status", "Статус расчёта"), ("status", "Статус"),
            ("contact_models", "Модели контактов"), ("materials", "Материалы"),
        ):
            if key in manifest and manifest[key] not in (None, "", [], {}):
                metadata.append(f"{label}: {self._display_meta(manifest[key])}")
        source = descriptor.get("source") or descriptor.get("source_path") or ""
        summary_text = (
            f"Набор: {name}. Источник: {source or 'не указан'}. "
            f"Объём в памяти: {profile['memory_mib']:.2f} MiB. "
            f"Пропущенные ячейки: {profile['missing_cells']:,} "
            f"({profile['missing_pct']:.2f}%). "
            f"Повторяющиеся строки: {profile['duplicate_rows']:,}. "
            f"Числовые поля: {profile['numeric_columns']:,}; "
            f"категориальные: {profile['categorical_columns']:,}."
        )
        summary_text += (
            "\n" + "\n".join(metadata) if metadata else
            "\nМетаданные Study, завершения расчёта, материалов и моделей контакта "
            "не найдены в доступном манифесте."
        )
        self.summary.setText(summary_text)

        speed_column = self._find_column(
            frame, ("speed", "particle_speed", "velocity_magnitude", "velocity magnitude")
        )
        warnings = []
        if not id_column:
            warnings.append("устойчивый ID частиц не найден — Particle Count по частицам недоступен")
        if time_name is None:
            warnings.append("временная ось не распознана")
        if profile["missing_cells"]:
            warnings.append(f"есть пропущенные ячейки: {profile['missing_cells']:,}")
        if speed_column:
            speed = pd.to_numeric(frame[speed_column], errors="coerce")
            finite = speed[np.isfinite(speed)]
            if len(finite):
                warnings.append(
                    f"максимум {speed_column}: {finite.max():.6g} в исходных единицах; "
                    "аномальность требует заданного порога"
                )
        warnings.append("выход за пределы домена не проверен: границы домена не подтверждены")
        self.diagnostics.setText("Диагностика: " + "; ".join(warnings))

        field_profile = profile_frame(frame).rename(columns={
            "field": "Поле", "dtype": "Тип", "kind": "Класс", "rows": "Строк",
            "valid": "Заполнено", "missing": "Пропуски", "missing_pct": "Пропуски, %",
            "unique": "Уникальных", "unique_pct": "Уникальных, %",
            "memory_bytes": "Память, байт", "finite": "Конечных", "non_finite": "NaN/Inf",
            "min": "Минимум", "p01": "P01", "q25": "P25", "mean": "Среднее",
            "std": "СКО", "median": "Медиана", "q75": "P75", "p99": "P99",
            "max": "Максимум", "top": "Частое значение",
            "top_count": "Частое значение, n", "sample": "Примеры",
        })
        self.model.set_frame(field_profile)


def descriptor_entity(descriptor: dict) -> str:
    entity = descriptor.get("entity", "Расчёт")
    return {"Particles": "Частицы", "ContactData": "Контакты", "Geometry": "Геометрия"}.get(entity, str(entity))


class MainWindow(QMainWindow):
    """General-purpose Rocky result exploration and post-processing workspace."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rocky DEM Advanced | Simulation Post-Processing")
        self.resize(1600, 1000)
        self.setMinimumSize(1180, 760)

        self.datasets: dict[str, pd.DataFrame] = {}
        self.dataset_sources: dict[str, str] = {}
        self.dataset_descriptors: dict[str, dict] = {}
        self.dataset_geometries: dict[str, dict] = {}
        self.pipelines: dict[str, DataPipeline] = {}
        self.manifest: dict = {}
        self.run_groups: dict[str, list[str]] = {}
        self.run_titles: dict[str, str] = {}
        self.run_manifests: dict[str, dict] = {}
        self.active_run_id: str | None = None
        self.run_view_frames: dict[str, pd.DataFrame | None] = {}
        self.active_view_key = "overview"
        self.active_tree_selection: tuple[str, str] = ("view", "overview")
        self.time_records: list[dict] = []
        self.active_dataset: str | None = None
        self.filtered_frame: pd.DataFrame | None = None
        self.current_time_column: str | None = None
        self.time_values: list[float] = []
        self.current_time_index = 0
        self.import_worker: ImportWorker | None = None
        self.import_dialog: QProgressDialog | None = None
        self.workspace_worker: WorkspaceLoadWorker | None = None
        self.workspace_dialog: QProgressDialog | None = None
        self.pending_workspace_session: dict | None = None

        self._create_actions()
        self._build_workspace()
        self._build_docks()
        self._build_timeline()
        self._build_menus()
        self._build_toolbar()
        self.setStatusBar(QStatusBar())
        self._load_demo_data()
        self.statusBar().showMessage("Демонстрационные данные. Импортируйте результаты Rocky для анализа.")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _create_actions(self) -> None:
        self.action_open_file = QAction("Импорт таблицы…", self)
        self.action_open_file.triggered.connect(self.open_file)
        self.action_open_folder = QAction("Импорт папки Rocky…", self)
        self.action_open_folder.triggered.connect(self.open_folder)
        self.action_open_workspace = QAction("Открыть рабочий сеанс…", self)
        self.action_open_workspace.setShortcut(QKeySequence("Ctrl+O"))
        self.action_open_workspace.triggered.connect(self.open_workspace)
        self.action_save_workspace = QAction("Сохранить рабочий сеанс…", self)
        self.action_save_workspace.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.action_save_workspace.triggered.connect(self.save_workspace)
        self.action_export = QAction("Экспорт выбранных данных…", self)
        self.action_export.triggered.connect(self.export_filtered_data)
        self.action_save_recipe = QAction("Сохранить Pipeline как шаблон…", self)
        self.action_save_recipe.triggered.connect(self.save_pipeline_recipe)
        self.action_load_recipe = QAction("Загрузить шаблон Pipeline…", self)
        self.action_load_recipe.triggered.connect(self.load_pipeline_recipe)
        self.action_exit = QAction("Выход", self)
        self.action_exit.triggered.connect(self.close)
        self.action_reset_filter = QAction("Сбросить Pipeline активного набора", self)
        self.action_reset_filter.triggered.connect(self.reset_pipeline)
        self.action_command_search = QAction("Быстрый поиск команд", self)
        self.action_command_search.setShortcuts([QKeySequence("Ctrl+K"), QKeySequence("Ctrl+Space")])
        self.action_command_search.setShortcutContext(Qt.WindowShortcut)
        self.action_command_search.triggered.connect(self.focus_command_search)
        self.addAction(self.action_command_search)

    def _build_workspace(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(5, 5, 5, 2)
        self.workspace_tabs = QTabWidget()

        # Five primary work areas; the analysis widgets are grouped by purpose.
        self.overview_page = OverviewPage()
        self.spatial_view = SpatialView()
        self.particle_analysis_page = ParticleAnalysisPage()
        self.distribution_page = DistributionPage()
        self.granulometry_page = GranulometryPage()
        self.spatial_selection_page = SpatialSelectionPage()
        self.contact_analysis_page = ContactAnalysisPage()
        self.boundary_interaction_page = BoundaryInteractionPage()
        self.plot_page = PlotPage()
        self.flow_analysis_page = FlowAnalysisPage()
        self.signal_analysis_page = SignalAnalysisPage()
        self.vibration_analysis_page = VibrationAnalysisPage()
        self.analysis_page = AnalysisToolsPage(include_builtins=False)

        self.particle_tabs = QTabWidget()
        self.particle_tabs.addTab(self.spatial_view, "3D-сцена")
        self.particle_tabs.addTab(self.particle_analysis_page, "Трекинг и кинематика")
        self.particle_tabs.addTab(self.distribution_page, "Распределения")
        self.particle_tabs.addTab(self.granulometry_page, "Гранулометрия")
        self.particle_tabs.addTab(self.spatial_selection_page, "Пространственные выборки")

        self.statistics_tabs = QTabWidget()
        self.statistics_tabs.addTab(self.plot_page, "Графики")
        self.statistics_tabs.addTab(self.flow_analysis_page, "Измерительные сечения и RTD")
        self.statistics_tabs.addTab(self.signal_analysis_page, "Временные сигналы и FFT")
        self.statistics_tabs.addTab(self.vibration_analysis_page, "Вибрационный анализ")
        self.statistics_tabs.addTab(self.analysis_page, "Расширения")

        self.eulerian_page = QWidget()
        eulerian_layout = QVBoxLayout(self.eulerian_page)
        eulerian_note = QLabel(
            "Eulerian Statistics — следующий этап реализации. Для расчёта нужны координаты частиц, "
            "выбранные скалярные/векторные поля, явное определение единиц и параметры регулярной сетки. "
            "Текущая версия не создаёт непрерывные поля и не показывает неподтверждённые значения."
        )
        eulerian_note.setWordWrap(True)
        eulerian_note.setStyleSheet("color:#fbbf24;padding:12px;background:#282c35;border-radius:6px")
        eulerian_layout.addWidget(eulerian_note)
        eulerian_layout.addStretch(1)
        self.statistics_tabs.addTab(self.eulerian_page, "Eulerian Statistics (в разработке)")

        self.workspace_tabs.addTab(self.overview_page, "Дашборд / Обзор")
        self.workspace_tabs.addTab(self.particle_tabs, "Анализ частиц")
        self.workspace_tabs.addTab(self.contact_analysis_page, "Контакты и силы")
        self.workspace_tabs.addTab(self.boundary_interaction_page, "Взаимодействие с границами")
        self.workspace_tabs.addTab(self.statistics_tabs, "Статистика и графики")

        self.workspace_tabs.tabBar().hide()
        self.particle_tabs.tabBar().hide()
        self.statistics_tabs.tabBar().hide()
        layout.addWidget(self.workspace_tabs, 1)
        self.setCentralWidget(central)

    def _build_docks(self) -> None:
        self.explorer_dock = QDockWidget("Проект и анализы", self)
        self.explorer_dock.setObjectName("ProjectExplorerDock")
        self.project_tree = QTreeWidget()
        self.project_tree.setHeaderHidden(True)
        self.project_tree.setIndentation(16)
        self.project_tree.setAnimated(True)
        self.project_tree.setUniformRowHeights(True)
        self.project_tree.currentItemChanged.connect(self._project_item_changed)
        self.explorer_dock.setWidget(self.project_tree)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.explorer_dock)

        self.properties_dock = QDockWidget("Свойства и обработка", self)
        self.properties_dock.setObjectName("PropertiesDock")
        self.properties_tabs = QTabWidget()

        properties_page = QWidget()
        properties_layout = QVBoxLayout(properties_page)
        self.properties_summary = QLabel("Выберите объект анализа.")
        self.properties_summary.setWordWrap(True)
        self.properties_summary.setStyleSheet("color:#94a3b8;padding:5px")
        properties_layout.addWidget(self.properties_summary)
        self.properties_table = QTableView()
        self.properties_model = DataFrameTableModel()
        self.properties_table.setModel(self.properties_model)
        self.properties_table.setAlternatingRowColors(True)
        properties_layout.addWidget(self.properties_table, 1)
        self.properties_tabs.addTab(properties_page, "Свойства")

        self.pipeline_page = QWidget()
        pipeline_layout = QVBoxLayout(self.pipeline_page)
        pipeline_layout.setContentsMargins(8, 8, 8, 8)
        self.pipeline_info = QLabel("Pipeline активной сущности.")
        self.pipeline_info.setWordWrap(True)
        pipeline_layout.addWidget(self.pipeline_info)

        filter_group = QGroupBox("Фильтр строк")
        filter_layout = QVBoxLayout(filter_group)
        self.filter_expression = QLineEdit()
        self.filter_expression.setPlaceholderText("Например: diameter > 0.001 and speed > 0.2")
        filter_layout.addWidget(self.filter_expression)
        self.filter_help = QLabel(
            "Без изменения исходного набора. Для полей с пробелами: col('Coordinate : X')."
        )
        self.filter_help.setWordWrap(True)
        self.filter_help.setStyleSheet("color:#94a3b8;font-size:9pt")
        filter_layout.addWidget(self.filter_help)
        filter_buttons = QHBoxLayout()
        add_filter = QPushButton("Добавить")
        add_filter.clicked.connect(self.add_filter)
        remove_filter = QPushButton("Удалить")
        remove_filter.clicked.connect(self.remove_filter)
        reset_filter = QPushButton("Сбросить")
        reset_filter.clicked.connect(self.reset_pipeline)
        filter_buttons.addWidget(add_filter)
        filter_buttons.addWidget(remove_filter)
        filter_buttons.addWidget(reset_filter)
        filter_layout.addLayout(filter_buttons)
        pipeline_layout.addWidget(filter_group)

        calculator_group = QGroupBox("Вычисляемое поле")
        calculator_layout = QVBoxLayout(calculator_group)
        self.derived_name = QLineEdit()
        self.derived_name.setPlaceholderText("Имя величины, например speed")
        calculator_layout.addWidget(self.derived_name)
        self.derived_expression = QLineEdit()
        self.derived_expression.setPlaceholderText("sqrt(vx**2 + vy**2)")
        calculator_layout.addWidget(self.derived_expression)
        self.calculator_help = QLabel(
            "Безопасные числовые выражения. Новая величина добавляется в результат Pipeline, "
            "исходный набор не изменяется."
        )
        self.calculator_help.setWordWrap(True)
        self.calculator_help.setStyleSheet("color:#94a3b8;font-size:9pt")
        calculator_layout.addWidget(self.calculator_help)
        calculate_field = QPushButton("Вычислить")
        calculate_field.clicked.connect(self.add_derived_field)
        calculator_layout.addWidget(calculate_field)
        pipeline_layout.addWidget(calculator_group)

        self.pipeline_tree = QTreeWidget()
        self.pipeline_tree.setHeaderHidden(True)
        self.pipeline_tree.setUniformRowHeights(True)
        self.pipeline_tree.itemChanged.connect(self._pipeline_item_changed)
        pipeline_layout.addWidget(self.pipeline_tree, 1)
        self.properties_tabs.addTab(self.pipeline_page, "Pipeline")
        self.properties_dock.setWidget(self.properties_tabs)
        self.addDockWidget(Qt.RightDockWidgetArea, self.properties_dock)

        self.inspector_dock = QDockWidget("Данные текущего шага", self)
        self.inspector_dock.setObjectName("DataInspectorDock")
        inspector = QWidget()
        inspector_layout = QVBoxLayout(inspector)
        inspector_layout.setContentsMargins(4, 4, 4, 4)
        self.inspector_summary = QLabel("Нет активного набора данных.")
        self.inspector_summary.setStyleSheet("color:#94a3b8")
        inspector_layout.addWidget(self.inspector_summary)
        self.inspector_table = QTableView()
        self.inspector_model = DataFrameTableModel()
        self.inspector_table.setModel(self.inspector_model)
        self.inspector_table.setAlternatingRowColors(True)
        inspector_layout.addWidget(self.inspector_table, 1)
        self.inspector_dock.setWidget(inspector)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.inspector_dock)

        self.resizeDocks([self.explorer_dock, self.properties_dock], [260, 360], Qt.Horizontal)
        self.resizeDocks([self.inspector_dock], [220], Qt.Vertical)

    def _build_timeline(self) -> None:
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 4, 8, 4)
        self.play_button = QPushButton("▶")
        self.play_button.setFixedWidth(38)
        self.play_button.clicked.connect(self.toggle_playback)
        self.previous_button = QPushButton("◀")
        self.previous_button.setFixedWidth(34)
        self.previous_button.clicked.connect(
            lambda: self.time_slider.setValue(max(0, self.time_slider.value() - 1))
        )
        self.next_button = QPushButton("▶|")
        self.next_button.setFixedWidth(34)
        self.next_button.clicked.connect(
            lambda: self.time_slider.setValue(min(
                self.time_slider.maximum(), self.time_slider.value() + 1
            ))
        )
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.setEnabled(False)
        self.time_slider.valueChanged.connect(self._time_index_changed)
        self.time_label = QLabel("Временная шкала недоступна")
        self.time_label.setMinimumWidth(210)
        self.time_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(QLabel("Время расчёта"))
        row.addWidget(self.play_button)
        row.addWidget(self.previous_button)
        row.addWidget(self.time_slider, 1)
        row.addWidget(self.next_button)
        row.addWidget(self.time_label)
        self.centralWidget().layout().addWidget(bar)
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(100)
        self.play_timer.timeout.connect(self._advance_time)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("Файл")
        file_menu.addAction(self.action_open_workspace)
        file_menu.addAction(self.action_save_workspace)
        file_menu.addSeparator()
        file_menu.addAction(self.action_open_file)
        file_menu.addAction(self.action_open_folder)
        file_menu.addSeparator()
        file_menu.addAction(self.action_export)
        file_menu.addSeparator()
        file_menu.addAction(self.action_save_recipe)
        file_menu.addAction(self.action_load_recipe)
        file_menu.addSeparator()
        file_menu.addAction(self.action_exit)

        data_menu = self.menuBar().addMenu("Данные")
        data_menu.addAction(self.action_reset_filter)

        view_menu = self.menuBar().addMenu("Вид")
        for dock in (self.explorer_dock, self.properties_dock, self.inspector_dock):
            view_menu.addAction(dock.toggleViewAction())
        view_menu.addSeparator()
        for index in range(self.workspace_tabs.count()):
            action = QAction(self.workspace_tabs.tabText(index), self)
            action.triggered.connect(lambda _checked=False, i=index: self.workspace_tabs.setCurrentIndex(i))
            view_menu.addAction(action)

        tools_menu = self.menuBar().addMenu("Инструменты")
        action = QAction("Инструменты анализа", self)
        action.triggered.connect(lambda: self._navigate_to_view("extensions"))
        tools_menu.addAction(action)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Основные действия", self)
        toolbar.setMovable(False)
        toolbar.addAction(self.action_open_workspace)
        toolbar.addAction(self.action_save_workspace)
        toolbar.addSeparator()
        toolbar.addAction(self.action_open_file)
        toolbar.addAction(self.action_open_folder)
        toolbar.addSeparator()
        toolbar.addAction(self.action_export)
        toolbar.addAction(self.action_save_recipe)
        toolbar.addSeparator()
        self.command_search = QLineEdit()
        self.command_search.setPlaceholderText("Команды…  Ctrl+K")
        self.command_search.setClearButtonEnabled(True)
        self.command_search.setMaximumWidth(290)
        self.quick_commands = {
            "Открыть рабочий сеанс…": self.open_workspace,
            "Сохранить рабочий сеанс…": self.save_workspace,
            "Импорт таблицы…": self.open_file,
            "Импорт папки Rocky…": self.open_folder,
            "Экспорт выбранных данных…": self.export_filtered_data,
            "3D View": lambda: self._navigate_to_view("scene"),
            "Графики": lambda: self._navigate_to_view("plots"),
            "Обзор данных": lambda: self._navigate_to_view("overview"),
            "Инструменты анализа": lambda: self._navigate_to_view("extensions"),
            "Проводник проекта": lambda: self.explorer_dock.setVisible(True),
            "Pipeline": lambda: (self.explorer_dock.setVisible(True), self.properties_tabs.setCurrentWidget(self.pipeline_page)),
            "Свойства": lambda: self.properties_dock.setVisible(True),
            "Data Inspector": lambda: self.inspector_dock.setVisible(True),
            "Сбросить Pipeline": self.reset_pipeline,
        }
        completer = QCompleter(list(self.quick_commands), self)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        completer.setCompletionMode(QCompleter.PopupCompletion)
        self.command_search.setCompleter(completer)
        self.command_search.returnPressed.connect(self._execute_quick_command)
        completer.activated[str].connect(self._execute_quick_command)
        toolbar.addWidget(self.command_search)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

    # ------------------------------------------------------------------
    # Data import and project navigation
    # ------------------------------------------------------------------
    def _unique_name(self, name: str) -> str:
        candidate = name
        counter = 2
        while candidate in self.datasets:
            candidate = f"{name} ({counter})"
            counter += 1
        return candidate

    def _add_dataset(
        self, name: str, frame: pd.DataFrame, source: str,
        source_info: dict | None = None, geometry: dict | None = None,
    ) -> str:
        key = self._unique_name(name)
        descriptor = dict(source_info or {})
        descriptor.setdefault("source_kind", "file")
        descriptor.setdefault("source_path", source)
        descriptor.setdefault("source_key", "")
        columns = {str(column).strip().lower() for column in frame.columns}
        particle_like = (
            {"x", "y", "z"}.issubset(columns)
            and bool(columns.intersection({"particle_id", "particle id", "id"}))
            and bool(columns.intersection({"time", "time_s", "time (s)", "simulation time", "t"}))
        )
        entity = str(descriptor.get("entity") or (
            "Geometry" if geometry is not None else "Particles" if particle_like else "Study"
        ))
        data_kind = str(descriptor.get("data_kind") or (
            "geometry" if geometry is not None else "particle_snapshots" if particle_like else "table"
        ))
        run_id = str(descriptor.get("run_id") or f"dataset:{key}")
        run_title = str(descriptor.get("run_title") or Path(source).stem or key)

        self.datasets[key] = frame
        self.dataset_sources[key] = source
        self.pipelines[key] = DataPipeline()
        if geometry is not None:
            self.dataset_geometries[key] = geometry
        self.dataset_descriptors[key] = {
            "source_kind": descriptor["source_kind"],
            "source_path": str(descriptor.get("source_path", "") or ""),
            "source_key": str(descriptor.get("source_key", "") or ""),
            "source": str(source or ""),
            "run_id": run_id, "run_title": run_title,
            "entity": entity, "data_kind": data_kind,
            "source_file": str(descriptor.get("source_file", "") or ""),
            "manifest_name": str(descriptor.get("manifest_name", "") or ""),
            "time_step_index": descriptor.get("time_step_index"),
        }
        self.run_groups.setdefault(run_id, []).append(key)
        self.run_titles[run_id] = run_title
        if self.active_dataset is None:
            self.active_dataset, self.active_run_id = key, run_id
        return key

    def open_file(self) -> None:
        extensions = " ".join(f"*{suffix}" for suffix in sorted(SUPPORTED_IMPORT))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Импорт данных", "", f"Поддерживаемые таблицы ({extensions})"
        )
        if paths:
            self._start_import(paths, folder_mode=False)

    def open_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Папка экспорта Rocky")
        if path:
            self._start_import([path], folder_mode=True)

    def _start_import(self, paths: list[str], *, folder_mode: bool) -> None:
        if self.import_worker is not None or self.workspace_worker is not None:
            QMessageBox.information(
                self, "Импорт уже выполняется",
                "Дождитесь завершения текущей операции или отмените её.",
            )
            return
        worker = ImportWorker(paths=paths, folder_mode=folder_mode)
        dialog = QProgressDialog("Подготовка импорта…", "Отмена", 0, 0, self)
        dialog.setWindowTitle("Импорт данных")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(350)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(worker.cancel)

        worker.signals.progress.connect(self._import_progress)
        worker.signals.finished.connect(self._import_finished)
        worker.signals.failed.connect(self._import_failed)
        worker.signals.cancelled.connect(self._import_cancelled)

        self.import_worker = worker
        self.import_dialog = dialog
        self.action_open_file.setEnabled(False)
        self.action_open_folder.setEnabled(False)
        self.statusBar().showMessage("Импорт данных выполняется в фоновом потоке…")
        dialog.show()
        QThreadPool.globalInstance().start(worker)

    def _import_progress(self, message: str) -> None:
        if self.import_dialog is not None:
            self.import_dialog.setLabelText(message)

    def _finish_import_ui(self) -> None:
        if self.import_dialog is not None:
            self.import_dialog.close()
            self.import_dialog.deleteLater()
        self.import_dialog = None
        self.import_worker = None
        self.action_open_file.setEnabled(True)
        self.action_open_folder.setEnabled(True)

    def _import_finished(self, payload: dict) -> None:
        self._finish_import_ui()
        imported = []
        manifest = payload.get("manifest", {})
        for dataset in payload.get("datasets", []):
            name = self._add_dataset(
                str(dataset["name"]), dataset["frame"], str(dataset.get("source", "")),
                source_info=dataset, geometry=dataset.get("geometry"),
            )
            imported.append(name)
        self.manifest = manifest
        for run_id in {self.dataset_descriptors[name]["run_id"] for name in imported}:
            self.run_manifests[run_id] = manifest
        if imported:
            self.active_run_id = self.dataset_descriptors[imported[0]].get("run_id")
            initial = self._find_run_dataset(
                entity="Particles", kinds=("particle_snapshots",), run_id=self.active_run_id
            ) or imported[0]
            default_view = (
                "scene" if self.dataset_descriptors.get(initial, {}).get("entity") == "Particles"
                else "contacts" if self.dataset_descriptors.get(initial, {}).get("entity") == "ContactData"
                else "overview"
            )
            self.active_dataset = initial
            self.active_view_key = default_view
            self.active_tree_selection = ("view", default_view)
            self._refresh_project_tree()
            self._refresh_dataset_workspace()
            self._show_view(default_view)
        warnings = manifest.get("warnings", [])
        if warnings:
            preview = "\n".join(str(warning) for warning in warnings[:15])
            QMessageBox.warning(
                self, "Предупреждения импорта",
                preview + (f"\n… и ещё {len(warnings) - 15}" if len(warnings) > 15 else ""),
            )
        self.statusBar().showMessage(
            f"Расчёт загружен как единый проект. Наборов: {len(imported)}."
        )

    def _import_failed(self, message: str) -> None:
        self._finish_import_ui()
        QMessageBox.critical(self, "Ошибка импорта", message)
        self.statusBar().showMessage("Импорт завершился с ошибкой.")

    def _import_cancelled(self) -> None:
        self._finish_import_ui()
        self.statusBar().showMessage("Импорт отменён. Уже загруженные наборы проекта не изменены.")

    # ------------------------------------------------------------------
    # Workspace sessions
    # ------------------------------------------------------------------
    def save_workspace(self) -> None:
        if not self.datasets:
            QMessageBox.information(self, "Нет данных", "Сеанс не содержит наборов данных.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить рабочий сеанс",
            "analysis_workspace.rws",
            "Рабочий сеанс Rocky DEM Advanced (*.rws *.json);;JSON (*.json)",
        )
        if not path:
            return
        if not Path(path).suffix:
            path += ".rws"
        try:
            descriptors = []
            for name in self.datasets:
                descriptor = dict(self.dataset_descriptors.get(name, {}))
                if not descriptor.get("source_kind"):
                    raise ValueError(f"Неизвестен источник набора данных: {name}")
                descriptors.append({
                    "name": name,
                    **descriptor,
                    "pipeline": self.pipelines.get(name, DataPipeline()).to_dict(),
                })
            session = {
                "application": "Rocky DEM Advanced",
                "schema_version": 1,
                "datasets": descriptors,
                "active_dataset": self.active_dataset,
                "active_time_field": self.current_time_column,
                "time_index": self.current_time_index,
                "workspace_tab": self.workspace_tabs.currentIndex(),
                "geometry": bytes(self.saveGeometry().toBase64()).decode("ascii"),
                "window_state": bytes(self.saveState().toBase64()).decode("ascii"),
            }
            saved = save_workspace_session(session, path)
            self.statusBar().showMessage(f"Рабочий сеанс сохранён: {saved}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения сеанса", str(exc))

    def open_workspace(self) -> None:
        if self.import_worker is not None or self.workspace_worker is not None:
            QMessageBox.information(
                self, "Операция уже выполняется",
                "Дождитесь завершения импорта или восстановления рабочего сеанса.",
            )
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Открыть рабочий сеанс",
            "",
            "Рабочий сеанс Rocky DEM Advanced (*.rws *.json);;JSON (*.json)",
        )
        if not path:
            return
        try:
            session = load_workspace_session(path)
            for descriptor in session["datasets"]:
                pipeline = DataPipeline.from_dict(descriptor.get("pipeline", {"steps": []}))
                # Check that every expression is valid before starting a potentially
                # expensive reload of the source files.
                pipeline
        except Exception as exc:
            QMessageBox.critical(self, "Некорректный рабочий сеанс", str(exc))
            return

        if self.datasets:
            answer = QMessageBox.question(
                self,
                "Заменить текущий проект?",
                "Открытие рабочего сеанса заменит все текущие наборы данных и Pipeline. "
                "Сначала сохраните текущий сеанс, если хотите к нему вернуться.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return

        worker = WorkspaceLoadWorker(datasets=session["datasets"])
        dialog = QProgressDialog("Подготовка восстановления…", "Отмена", 0, 0, self)
        dialog.setWindowTitle("Открытие рабочего сеанса")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(350)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(worker.cancel)
        worker.signals.progress.connect(dialog.setLabelText)
        worker.signals.finished.connect(self._workspace_restore_finished)
        worker.signals.failed.connect(self._workspace_restore_failed)
        worker.signals.cancelled.connect(self._workspace_restore_cancelled)

        self.workspace_worker = worker
        self.workspace_dialog = dialog
        self.pending_workspace_session = session
        self.action_open_file.setEnabled(False)
        self.action_open_folder.setEnabled(False)
        self.action_open_workspace.setEnabled(False)
        self.action_save_workspace.setEnabled(False)
        self.statusBar().showMessage("Восстановление рабочего сеанса…")
        dialog.show()
        QThreadPool.globalInstance().start(worker)

    def _finish_workspace_restore_ui(self) -> None:
        if self.workspace_dialog is not None:
            self.workspace_dialog.close()
            self.workspace_dialog.deleteLater()
        self.workspace_dialog = None
        self.workspace_worker = None
        self.action_open_file.setEnabled(True)
        self.action_open_folder.setEnabled(True)
        self.action_open_workspace.setEnabled(True)
        self.action_save_workspace.setEnabled(True)

    def _workspace_restore_finished(self, payload: dict) -> None:
        self._finish_workspace_restore_ui()
        session = self.pending_workspace_session or {}
        self.pending_workspace_session = None

        # Replace the current project only after at least one source was loaded.
        self.datasets.clear()
        self.run_groups.clear()
        self.run_titles.clear()
        self.run_manifests.clear()
        self.run_view_frames.clear()
        self.dataset_sources.clear()
        self.dataset_descriptors.clear()
        self.dataset_geometries.clear()
        self.pipelines.clear()
        self.active_dataset = None
        self.filtered_frame = None

        warnings = list(payload.get("warnings", []))
        for dataset in payload.get("datasets", []):
            name = self._add_dataset(
                str(dataset["name"]),
                dataset["frame"],
                str(dataset.get("source", "")),
                source_info=dataset,
                geometry=dataset.get("geometry"),
            )
            try:
                pipeline = DataPipeline.from_dict(
                    dataset.get("pipeline", {"steps": []})
                )
                pipeline.apply(self.datasets[name])
                self.pipelines[name] = pipeline
            except Exception as exc:
                warnings.append(
                    f"{name}: Pipeline не восстановлен и сброшен: {exc}"
                )

        self.manifest = {
            "warnings": warnings,
            "restored_manifests": payload.get("manifests", []),
        }
        for run_id in self.run_groups:
            self.run_manifests[run_id] = self.manifest
        self.active_dataset = (
            session.get("active_dataset")
            if session.get("active_dataset") in self.datasets
            else next(iter(self.datasets), None)
        )
        self.current_time_index = 0
        self._refresh_project_tree()
        if self.active_dataset is not None:
            self._activate_dataset(self.active_dataset)

        self.time_slider.setValue(
            min(int(session.get("time_index", 0)), self.time_slider.maximum())
        )

        tab_index = min(
            int(session.get("workspace_tab", 0)),
            max(0, self.workspace_tabs.count() - 1),
        )
        self.workspace_tabs.setCurrentIndex(tab_index)
        try:
            if session.get("geometry"):
                self.restoreGeometry(
                    QByteArray.fromBase64(session["geometry"].encode("ascii"))
                )
            if session.get("window_state"):
                self.restoreState(
                    QByteArray.fromBase64(session["window_state"].encode("ascii"))
                )
        except Exception as exc:
            warnings.append(f"Не удалось полностью восстановить расположение панелей: {exc}")

        if warnings:
            preview = "\n".join(str(item) for item in warnings[:15])
            QMessageBox.warning(
                self,
                "Рабочий сеанс открыт с предупреждениями",
                preview + (f"\n… и ещё {len(warnings) - 15}" if len(warnings) > 15 else ""),
            )
        self.statusBar().showMessage(
            f"Сеанс восстановлен. Загружено наборов: {len(self.datasets)}."
        )

    def _workspace_restore_failed(self, message: str) -> None:
        self._finish_workspace_restore_ui()
        self.pending_workspace_session = None
        QMessageBox.critical(self, "Ошибка восстановления сеанса", message)
        self.statusBar().showMessage("Рабочий сеанс не восстановлен; текущий проект оставлен без изменений.")

    def _workspace_restore_cancelled(self) -> None:
        self._finish_workspace_restore_ui()
        self.pending_workspace_session = None
        self.statusBar().showMessage("Восстановление сеанса отменено; текущий проект не изменён.")

    def focus_command_search(self) -> None:
        self.command_search.setFocus()
        self.command_search.selectAll()

    def _execute_quick_command(self, command: str | None = None) -> None:
        query = (command or self.command_search.text()).strip()
        if not query:
            return
        target = query.casefold()
        match = next(
            (
                callback for label, callback in self.quick_commands.items()
                if label.casefold() == target
            ),
            None,
        )
        if match is None:
            candidates = [
                (label, callback) for label, callback in self.quick_commands.items()
                if target in label.casefold()
            ]
            if len(candidates) == 1:
                match = candidates[0][1]
            elif candidates:
                self.command_search.setFocus()
                self.command_search.completer().complete()
                return
        self.command_search.clear()
        if match is None:
            self.statusBar().showMessage(f"Команда не найдена: {query}")
            return
        self.command_search.clearFocus()
        match()

    def _add_tree_group(self, parent, title: str):
        item = QTreeWidgetItem(parent, [title])
        item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
        return item

    def _add_tree_view(self, parent, title: str, key: str, enabled: bool = True):
        item = QTreeWidgetItem(parent, [title])
        item.setData(0, Qt.UserRole, ("view", key))
        item.setDisabled(not enabled)
        self.nav_items[key] = item
        return item

    def _has_entity(self, entity: str) -> bool:
        names = self.run_groups.get(self.active_run_id or "", []) or list(self.datasets)
        return any(self.dataset_descriptors.get(name, {}).get("entity") == entity for name in names)

    def _refresh_project_tree(self) -> None:
        self.project_tree.blockSignals(True)
        self.project_tree.clear()
        self.nav_items = {}
        project = QTreeWidgetItem(self.project_tree, ["Проект"])
        project.setFlags(project.flags() & ~Qt.ItemIsSelectable)
        self._add_tree_view(project, "Обзор", "overview", bool(self.datasets))

        particle_group = self._add_tree_group(project, "Частицы")
        has_particles = self._has_entity("Particles")
        for title, key in (
            ("3D-сцена", "scene"),
            ("Траектории и кинематика", "particle_kinematics"),
            ("Распределения свойств", "distribution"),
            ("Гранулометрия", "granulometry"),
            ("Пространственные выборки", "spatial_selection"),
            ("Измерительные сечения и RTD", "flow"),
            ("Вибрационный анализ", "vibration"),
        ):
            self._add_tree_view(particle_group, title, key, has_particles)
        particle_group.setExpanded(True)

        contact_group = self._add_tree_group(project, "Контакты и силы")
        has_contacts = self._has_entity("ContactData")
        self._add_tree_view(contact_group, "Анализ контактов", "contacts", has_contacts)
        self._add_tree_view(contact_group, "Взаимодействие с границами", "boundaries", has_contacts)

        history_group = self._add_tree_group(project, "История расчёта")
        has_curves = any(
            descriptor.get("data_kind") == "curve"
            for descriptor in self.dataset_descriptors.values()
        )
        self._add_tree_view(history_group, "Графики", "plots", has_curves or bool(self.datasets))
        self._add_tree_view(history_group, "Временные сигналы и FFT", "signals", has_curves or bool(self.datasets))
        self._add_tree_view(history_group, "Расширения", "extensions", bool(self.datasets))

        sources_group = self._add_tree_group(project, "Источники данных")
        for run_id, names in self.run_groups.items():
            run_item = self._add_tree_group(sources_group, self.run_titles.get(run_id, "Расчёт"))
            run_item.setToolTip(0, run_id)
            for name in names:
                descriptor = self.dataset_descriptors.get(name, {})
                child = QTreeWidgetItem([
                    dataset_display_name(name, descriptor) + f"  ({len(self.datasets[name]):,})"
                ])
                child.setData(0, Qt.UserRole, ("dataset", name))
                child.setToolTip(0, self.dataset_sources.get(name, ""))
                run_item.addChild(child)
        sources_group.setExpanded(False)
        project.setExpanded(True)

        selected = None
        if self.active_tree_selection[0] == "view":
            selected = self.nav_items.get(self.active_tree_selection[1])
        elif self.active_tree_selection[0] == "dataset":
            target = self.active_tree_selection[1]
            for i in range(sources_group.childCount()):
                run_item = sources_group.child(i)
                for j in range(run_item.childCount()):
                    child = run_item.child(j)
                    if child.data(0, Qt.UserRole) == ("dataset", target):
                        sources_group.setExpanded(True)
                        run_item.setExpanded(True)
                        selected = child
                        break
                if selected is not None:
                    break
        if selected is not None:
            self.project_tree.setCurrentItem(selected)
        self.project_tree.resizeColumnToContents(0)
        self.project_tree.blockSignals(False)

    def _dataset_for_view(self, key: str) -> str | None:
        entity = None
        kinds: tuple[str, ...] = ()
        if key in {
            "scene", "particle_kinematics", "distribution", "granulometry",
            "spatial_selection", "flow", "vibration",
        }:
            entity, kinds = "Particles", ("particle_snapshots",)
        elif key in {"contacts", "boundaries"}:
            entity, kinds = "ContactData", ("contact_grid_functions", "contact_grid_function")
        elif key in {"plots", "signals"}:
            kinds = ("curve",)

        def search(names):
            for name in names:
                descriptor = self.dataset_descriptors.get(name, {})
                if entity and descriptor.get("entity") != entity:
                    continue
                if kinds and descriptor.get("data_kind") not in kinds:
                    continue
                return name
            return None

        local = search(self.run_groups.get(self.active_run_id or "", []))
        if local:
            return local
        if entity is not None or kinds:
            for names in self.run_groups.values():
                found = search(names)
                if found:
                    return found
            return None
        return self.active_dataset or next(iter(self.datasets), None)

    def _show_view(self, key: str) -> None:
        if key == "overview":
            self.workspace_tabs.setCurrentWidget(self.overview_page)
        elif key == "scene":
            self.workspace_tabs.setCurrentWidget(self.particle_tabs)
            self.particle_tabs.setCurrentWidget(self.spatial_view)
        elif key == "particle_kinematics":
            self.workspace_tabs.setCurrentWidget(self.particle_tabs)
            self.particle_tabs.setCurrentWidget(self.particle_analysis_page)
        elif key == "distribution":
            self.workspace_tabs.setCurrentWidget(self.particle_tabs)
            self.particle_tabs.setCurrentWidget(self.distribution_page)
        elif key == "granulometry":
            self.workspace_tabs.setCurrentWidget(self.particle_tabs)
            self.particle_tabs.setCurrentWidget(self.granulometry_page)
        elif key == "spatial_selection":
            self.workspace_tabs.setCurrentWidget(self.particle_tabs)
            self.particle_tabs.setCurrentWidget(self.spatial_selection_page)
        elif key == "flow":
            self.workspace_tabs.setCurrentWidget(self.statistics_tabs)
            self.statistics_tabs.setCurrentWidget(self.flow_analysis_page)
        elif key == "vibration":
            self.workspace_tabs.setCurrentWidget(self.statistics_tabs)
            self.statistics_tabs.setCurrentWidget(self.vibration_analysis_page)
        elif key == "contacts":
            self.workspace_tabs.setCurrentWidget(self.contact_analysis_page)
        elif key == "boundaries":
            self.workspace_tabs.setCurrentWidget(self.boundary_interaction_page)
        elif key == "plots":
            self.workspace_tabs.setCurrentWidget(self.statistics_tabs)
            self.statistics_tabs.setCurrentWidget(self.plot_page)
        elif key == "signals":
            self.workspace_tabs.setCurrentWidget(self.statistics_tabs)
            self.statistics_tabs.setCurrentWidget(self.signal_analysis_page)
        elif key == "extensions":
            self.workspace_tabs.setCurrentWidget(self.statistics_tabs)
            self.statistics_tabs.setCurrentWidget(self.analysis_page)

    def _navigate_to_view(self, key: str) -> None:
        self.active_view_key = key
        self.active_tree_selection = ("view", key)
        name = self._dataset_for_view(key)
        requires_entity = key in {
            "scene", "particle_kinematics", "distribution", "granulometry",
            "spatial_selection", "flow", "vibration", "contacts", "boundaries",
        }
        if name and name in self.datasets and name != self.active_dataset:
            self.active_dataset = name
            self.active_run_id = self.dataset_descriptors.get(name, {}).get("run_id")
            self.current_time_index = 0
            self._refresh_dataset_workspace()
        elif name is None and requires_entity:
            self.active_dataset = None
            self._clear_workspace()
        self._show_view(key)
        self._refresh_project_tree()
        if name is None and requires_entity:
            self.statusBar().showMessage("Для выбранного анализа нет соответствующего набора данных.")

    def _navigate_to_dataset(self, name: str) -> None:
        if name not in self.datasets:
            return
        descriptor = self.dataset_descriptors.get(name, {})
        key = (
            "scene" if descriptor.get("entity") == "Particles"
            else "contacts" if descriptor.get("entity") == "ContactData"
            else "plots" if descriptor.get("data_kind") == "curve"
            else "overview"
        )
        self.active_view_key = key
        self.active_tree_selection = ("dataset", name)
        if name != self.active_dataset:
            self.active_dataset = name
            self.active_run_id = descriptor.get("run_id")
            self.current_time_index = 0
            self._refresh_dataset_workspace()
        self._show_view(key)
        self._refresh_project_tree()

    def _project_item_changed(self, current: QTreeWidgetItem | None, _previous) -> None:
        if current is None:
            return
        item_data = current.data(0, Qt.UserRole)
        if not isinstance(item_data, tuple) or len(item_data) != 2:
            return
        kind, identifier = item_data
        if kind == "view":
            self._navigate_to_view(str(identifier))
        elif kind == "dataset":
            self._navigate_to_dataset(str(identifier))

    def _activate_dataset(self, name: str) -> None:
        if name not in self.datasets:
            return
        self.active_dataset = name
        self.active_run_id = self.dataset_descriptors.get(name, {}).get("run_id")
        self.current_time_index = 0
        self._refresh_project_tree()
        self._refresh_dataset_workspace()

    # Non-destructive processing pipeline
    # ------------------------------------------------------------------
    def _active_pipeline(self) -> DataPipeline:
        if self.active_dataset is None:
            return DataPipeline()
        return self.pipelines.setdefault(self.active_dataset, DataPipeline())

    def add_filter(self) -> None:
        if self.active_dataset is None:
            QMessageBox.information(self, "Нет набора данных", "Сначала импортируйте данные.")
            return
        expression = self.filter_expression.text().strip()
        if not expression:
            return
        try:
            # Validate against the current pipeline result. This lets filters
            # refer to fields derived by earlier Calculator steps.
            current = self._active_pipeline().apply(self.datasets[self.active_dataset])
            filter_frame(current, expression)
            self._active_pipeline().add_filter(expression)
            self.filter_expression.clear()
            self._refresh_dataset_workspace()
            self.statusBar().showMessage(f"Добавлен фильтр: {expression}")
        except FilterExpressionError as exc:
            QMessageBox.warning(self, "Ошибка фильтра", str(exc))

    def add_derived_field(self) -> None:
        if self.active_dataset is None:
            QMessageBox.information(self, "Нет набора данных", "Сначала импортируйте данные.")
            return
        output_name = self.derived_name.text().strip()
        expression = self.derived_expression.text().strip()
        if not output_name or not expression:
            QMessageBox.information(
                self, "Calculator", "Введите имя нового поля и математическое выражение."
            )
            return
        try:
            current = self._active_pipeline().apply(self.datasets[self.active_dataset])
            if output_name in current.columns:
                raise ValueError(f"Поле уже существует: {output_name}")
            evaluate_expression(current, expression)
            self._active_pipeline().add_derived_field(output_name, expression)
            self.derived_name.clear()
            self.derived_expression.clear()
            self._refresh_dataset_workspace()
            self.statusBar().showMessage(f"Добавлено производное поле: {output_name}")
        except (FilterExpressionError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Ошибка Calculator", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка Calculator", str(exc))

    def remove_filter(self) -> None:
        item = self.pipeline_tree.currentItem()
        if item is None:
            return
        index = item.data(0, Qt.UserRole)
        if index is None:
            return
        steps = self._active_pipeline().steps
        if 0 <= int(index) < len(steps):
            self._active_pipeline().remove_step(int(index))
            self._refresh_dataset_workspace()

    def reset_pipeline(self) -> None:
        if self.active_dataset is None:
            return
        self.pipelines[self.active_dataset] = DataPipeline()
        self._refresh_dataset_workspace()
        self.statusBar().showMessage("Pipeline активного набора сброшен; исходные данные не изменялись.")

    def _refresh_pipeline_tree(self) -> None:
        self.pipeline_tree.blockSignals(True)
        self.pipeline_tree.clear()
        pipeline = self._active_pipeline()
        for index, step in enumerate(pipeline.steps):
            item = QTreeWidgetItem([step.label])
            item.setData(0, Qt.UserRole, index)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if step.enabled else Qt.Unchecked)
            item.setToolTip(0, step.expression)
            self.pipeline_tree.addTopLevelItem(item)
        self.pipeline_info.setText(
            f"Активных операций: {sum(step.enabled for step in pipeline.steps)} / {len(pipeline.steps)}. "
            "Изменения применяются к представлению, оригинальный набор остаётся неизменным."
        )
        self.pipeline_tree.blockSignals(False)

    def _pipeline_item_changed(self, item: QTreeWidgetItem, _column: int) -> None:
        index = item.data(0, Qt.UserRole)
        if index is None:
            return
        steps = self._active_pipeline().steps
        if 0 <= int(index) < len(steps):
            steps[int(index)].enabled = item.checkState(0) == Qt.Checked
            self._refresh_dataset_workspace()

    def save_pipeline_recipe(self) -> None:
        if self.active_dataset is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить шаблон Pipeline", "analysis_recipe.json", "JSON (*.json)"
        )
        if not path:
            return
        data = {
            "application": "Rocky DEM Advanced",
            "schema_version": 1,
            "dataset_name": self.active_dataset,
            "pipeline": self._active_pipeline().to_dict(),
        }
        try:
            Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self.statusBar().showMessage(f"Шаблон Pipeline сохранён: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения шаблона", str(exc))

    def load_pipeline_recipe(self) -> None:
        if self.active_dataset is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Загрузить шаблон Pipeline", "", "JSON (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if data.get("application") != "Rocky DEM Advanced" or data.get("schema_version") != 1:
                raise ValueError("Файл не является совместимым шаблоном Rocky DEM Advanced.")
            pipeline = DataPipeline.from_dict(data.get("pipeline", {}))
            # Validate all enabled steps before replacing the current recipe.
            test_frame = self.datasets[self.active_dataset]
            pipeline.apply(test_frame)
            self.pipelines[self.active_dataset] = pipeline
            self._refresh_dataset_workspace()
            self.statusBar().showMessage(f"Шаблон Pipeline загружен: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка загрузки шаблона", str(exc))

    # ------------------------------------------------------------------
    # Timeline and data views
    # ------------------------------------------------------------------
    def _filtered_data(self) -> pd.DataFrame:
        if self.active_dataset is None:
            return pd.DataFrame()
        return self._active_pipeline().apply(self.datasets[self.active_dataset])

    def _processed_dataset(self, name: str) -> pd.DataFrame:
        return self.pipelines.get(name, DataPipeline()).apply(self.datasets[name])

    def _find_run_dataset(
        self, *, entity: str | None = None, kinds: tuple[str, ...] = (),
        run_id: str | None = None,
    ) -> str | None:
        run_id = run_id or self.active_run_id
        if not run_id:
            return None
        for name in self.run_groups.get(run_id, []):
            descriptor = self.dataset_descriptors.get(name, {})
            if entity and descriptor.get("entity") != entity:
                continue
            if kinds and descriptor.get("data_kind") not in kinds:
                continue
            return name
        return None

    def _active_run_geometry(self):
        for name in self.run_groups.get(self.active_run_id or "", []):
            geometry = self.dataset_geometries.get(name)
            if geometry is not None:
                return geometry
        return self.dataset_geometries.get(self.active_dataset or "")

    def _build_run_view_frames(self) -> dict[str, pd.DataFrame | None]:
        run_id = self.active_run_id
        names = self.run_groups.get(run_id or "", [])
        particle_name = self._find_run_dataset(
            entity="Particles", kinds=("particle_snapshots",), run_id=run_id
        )
        if particle_name is None:
            particle_name = next(
                (
                    name for name in names
                    if self.dataset_descriptors.get(name, {}).get("entity") == "Particles"
                    and {"x", "y", "z"}.issubset(
                        {str(column).strip().lower() for column in self.datasets[name].columns}
                    )
                ),
                None,
            )
        contact_items = [
            (name, self._processed_dataset(name))
            for name in names
            if self.dataset_descriptors.get(name, {}).get("entity") == "ContactData"
            and self.dataset_descriptors.get(name, {}).get("data_kind") in {
                "contact_grid_functions", "contact_grid_function"
            }
        ]
        contacts, contact_warnings = combine_snapshot_datasets(contact_items)
        curve_items = [
            (name, self._processed_dataset(name), self.dataset_descriptors.get(name, {}))
            for name in names
            if self.dataset_descriptors.get(name, {}).get("data_kind") == "curve"
        ]
        curves, curve_warnings = combine_curve_datasets(curve_items)
        if (contact_warnings or curve_warnings) and run_id:
            run_manifest = dict(self.run_manifests.get(run_id, self.manifest))
            run_manifest["analysis_warnings"] = list(contact_warnings) + list(curve_warnings)
            self.run_manifests[run_id] = run_manifest
        particles = self._processed_dataset(particle_name) if particle_name else None
        if particles is None and self.active_dataset:
            if self.dataset_descriptors.get(self.active_dataset, {}).get("entity") == "Particles":
                particles = self._processed_dataset(self.active_dataset)
        return {
            "particles": particles, "contacts": contacts,
            "curves": curves if not curves.empty else None,
        }

    def _refresh_dataset_workspace(self) -> None:
        if self.active_dataset is None:
            self._clear_workspace()
            return
        raw = self.datasets[self.active_dataset]
        try:
            self.filtered_frame = self._processed_dataset(self.active_dataset)
            self.run_view_frames = self._build_run_view_frames()
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка Pipeline", str(exc))
            self.filtered_frame = raw.copy()
            self.run_view_frames = {"particles": None, "contacts": None, "curves": None}
        particles = self.run_view_frames.get("particles")
        contacts = self.run_view_frames.get("contacts")
        curves = self.run_view_frames.get("curves")
        descriptor = self.dataset_descriptors.get(self.active_dataset, {})
        run_manifest = self.run_manifests.get(self.active_run_id or "", self.manifest)
        self._refresh_pipeline_tree()
        self.overview_page.set_frame(
            raw, self.run_titles.get(self.active_run_id or "", self.active_dataset),
            descriptor=descriptor, manifest=run_manifest,
        )
        self.particle_analysis_page.set_dataset(particles)
        self.distribution_page.set_frame(particles)
        self.granulometry_page.set_frame(particles)
        self.spatial_selection_page.set_frame(particles)
        self.flow_analysis_page.set_dataset(particles)
        self.vibration_analysis_page.set_dataset(particles)
        self.contact_analysis_page.set_dataset(contacts)
        self.boundary_interaction_page.set_dataset(contacts)
        statistics_frame = curves if curves is not None else particles
        self.plot_page.set_frame(statistics_frame)
        self.signal_analysis_page.set_frame(curves)
        self.analysis_page.set_frame(statistics_frame)
        self._refresh_properties(raw)
        self._refresh_timeline()
        self._refresh_time_dependent_views()

    def _refresh_properties(self, frame: pd.DataFrame) -> None:
        source = self.dataset_sources.get(self.active_dataset or "", "")
        descriptor = self.dataset_descriptors.get(self.active_dataset or "", {})
        processed = len(self.filtered_frame) if self.filtered_frame is not None else 0
        self.properties_summary.setText(
            f"Расчёт: {self.run_titles.get(self.active_run_id or '', '—')}\n"
            f"Сущность: {descriptor.get('entity', 'не определена')}\n"
            f"Набор: {self.active_dataset}\nИсточник: {source}\n"
            f"Записей: {len(frame):,}; после Pipeline: {processed:,}\n"
            "Единицы указываются только по подтверждённым метаданным."
        )
        records = []
        for column in frame.columns:
            series = frame[column]
            numeric = pd.to_numeric(series, errors="coerce")
            is_numeric = pd.api.types.is_numeric_dtype(series)
            records.append({
                "Поле": str(column), "Тип": str(series.dtype), "Единица": "не указана",
                "Происхождение": str(descriptor.get("source_kind", "исходный набор")),
                "Заполнено": int(series.notna().sum()), "Пропуски": int(series.isna().sum()),
                "Минимум": numeric.min() if is_numeric and numeric.notna().any() else "",
                "Максимум": numeric.max() if is_numeric and numeric.notna().any() else "",
            })
        self.properties_model.set_frame(pd.DataFrame(records))

    def _refresh_timeline(self) -> None:
        self.time_records = []
        particles = self.run_view_frames.get("particles")
        curves = self.run_view_frames.get("curves")
        frame = particles if particles is not None else curves
        if frame is not None and not frame.empty:
            physical_time = time_column(frame)
            if physical_time:
                values = pd.to_numeric(frame[physical_time], errors="coerce")
                if "time_step_index" in frame.columns:
                    steps = pd.to_numeric(frame["time_step_index"], errors="coerce")
                    indexed = pd.DataFrame({"time": values, "step": steps}).dropna(subset=["time"])
                    grouped = indexed.groupby("time", sort=True)["step"].first()
                    self.time_records = [
                        {"time": float(t), "step": int(step) if pd.notna(step) else None}
                        for t, step in grouped.items()
                    ]
                else:
                    self.time_records = [
                        {"time": float(value), "step": None}
                        for value in sorted(values.dropna().unique())
                    ]
        self.time_values = [record["time"] for record in self.time_records]
        self.current_time_column = time_column(
            self.run_view_frames.get("particles")
            if self.run_view_frames.get("particles") is not None
            else self.run_view_frames.get("curves")
        )
        self.current_time_index = min(self.current_time_index, max(0, len(self.time_values) - 1))
        self.time_slider.blockSignals(True)
        self.time_slider.setEnabled(bool(self.time_values))
        self.time_slider.setRange(0, max(0, len(self.time_values) - 1))
        self.time_slider.setValue(self.current_time_index)
        self.time_slider.blockSignals(False)

    def _frame_at_current_time(self, frame: pd.DataFrame | None) -> pd.DataFrame:
        if frame is None or frame.empty or not self.time_records:
            return frame if frame is not None else pd.DataFrame()
        record = self.time_records[self.current_time_index]
        if record.get("step") is not None:
            step_name = next(
                (column for column in ("time_step_index", "_time_step_index") if column in frame.columns),
                None,
            )
            if step_name:
                values = pd.to_numeric(frame[step_name], errors="coerce")
                return frame.loc[values == float(record["step"])]
        physical_time = time_column(frame)
        if physical_time:
            values = pd.to_numeric(frame[physical_time], errors="coerce")
            return frame.loc[values == float(record["time"])]
        return frame

    def _current_frame(self) -> pd.DataFrame:
        return self._frame_at_current_time(self.filtered_frame)

    def _refresh_time_dependent_views(self) -> None:
        particle_frame = self._frame_at_current_time(self.run_view_frames.get("particles"))
        contact_frame = self._frame_at_current_time(self.run_view_frames.get("contacts"))
        active_frame = self._current_frame()
        self.spatial_view.set_frame(particle_frame, geometry=self._active_run_geometry())
        self.contact_analysis_page.set_dataset(contact_frame if len(contact_frame.columns) else None)
        self.boundary_interaction_page.set_dataset(contact_frame if len(contact_frame.columns) else None)
        self.inspector_model.set_frame(active_frame.head(5000))
        if self.time_values:
            current = self.time_values[self.current_time_index]
            self.time_label.setText(
                f"{self.current_time_index + 1:,}/{len(self.time_values):,}    t = {current:.7g}"
            )
        else:
            self.time_label.setText("Временная шкала недоступна")
        self.inspector_summary.setText(
            f"Записей в текущем срезе: {len(active_frame):,}. "
            f"В таблице показано: {min(len(active_frame), 5000):,}."
        )
        entity = descriptor_entity(self.dataset_descriptors.get(self.active_dataset or "", {}))
        self.statusBar().showMessage(
            f"Расчёт: {self.run_titles.get(self.active_run_id or '', self.active_dataset)}. "
            f"Объект: {entity}. Записей в срезе: {len(active_frame):,}."
        )

    def _time_index_changed(self, index: int) -> None:
        if not self.time_values:
            return
        self.current_time_index = max(0, min(index, len(self.time_values) - 1))
        self._refresh_time_dependent_views()

    def toggle_playback(self) -> None:
        if not self.time_values:
            return
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.play_button.setText("▶")
        else:
            if self.time_slider.value() >= self.time_slider.maximum():
                self.time_slider.setValue(0)
            self.play_timer.start()
            self.play_button.setText("Ⅱ")

    def _advance_time(self) -> None:
        if self.time_slider.value() >= self.time_slider.maximum():
            self.play_timer.stop()
            self.play_button.setText("▶")
            return
        self.time_slider.setValue(self.time_slider.value() + 1)

    def _clear_workspace(self) -> None:
        self.filtered_frame = None
        self.run_view_frames = {}
        self.time_records = []
        self.time_values = []
        self.current_time_column = None
        self.current_time_index = 0
        self.particle_analysis_page.set_dataset(None)
        self.distribution_page.set_frame(None)
        self.granulometry_page.set_frame(None)
        self.spatial_selection_page.set_frame(None)
        self.flow_analysis_page.set_dataset(None)
        self.vibration_analysis_page.set_dataset(None)
        self.contact_analysis_page.set_dataset(None)
        self.boundary_interaction_page.set_dataset(None)
        self.plot_page.set_frame(None)
        self.signal_analysis_page.set_frame(None)
        self.analysis_page.set_frame(None)
        self.overview_page.set_frame(pd.DataFrame(), "—", descriptor={}, manifest={})
        self.spatial_view.set_frame(None)
        self.properties_summary.setText("Нет активного набора данных.")
        self.properties_model.set_frame(pd.DataFrame())
        self.inspector_model.set_frame(pd.DataFrame())
        self.inspector_summary.setText("Нет активного набора данных.")
        self.pipeline_tree.clear()
        self.pipeline_info.setText("Pipeline не выбран.")
        self.time_slider.blockSignals(True)
        self.time_slider.setEnabled(False)
        self.time_slider.setRange(0, 0)
        self.time_slider.setValue(0)
        self.time_slider.blockSignals(False)
        self.time_label.setText("Временная шкала недоступна")

    def export_filtered_data(self) -> None:
        if self.active_dataset is None:
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте набор данных.")
            return
        frame = self._filtered_data()
        dialog = ExportDialog(frame, self)
        if dialog.exec() != dialog.Accepted:
            return
        try:
            preset = dialog.preset()
            path, selected_filter = QFileDialog.getSaveFileName(
                self,
                "Экспорт выбранных данных",
                f"{self.active_dataset.replace('/', '_')}_export.csv",
                "CSV (*.csv);;Excel (*.xlsx);;Parquet (*.parquet)",
            )
            if not path:
                return
            suffix = Path(path).suffix.lower()
            if not suffix:
                if "Excel" in selected_filter:
                    path += ".xlsx"
                elif "Parquet" in selected_filter:
                    path += ".parquet"
                else:
                    path += ".csv"
            export_with_preset(frame, path, preset)
            exported = preset.apply(frame)
            self.statusBar().showMessage(
                f"Экспортировано {len(exported):,} строк и {len(exported.columns):,} полей: {path}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def _load_demo_data(self) -> None:
        demo_sets = create_demo_datasets()
        imported = []
        for name, frame in demo_sets.items():
            imported.append(self._add_dataset(
                name,
                frame,
                "Встроенные демонстрационные данные",
                source_info={
                    "source_kind": "demo",
                    "source_path": "",
                    "source_key": name,
                    "run_id": "demo:built-in",
                    "run_title": "Демонстрационные данные",
                    "entity": "Particles" if "Particle snapshots" in name else "Study",
                    "data_kind": "particle_snapshots" if "Particle snapshots" in name else "curve",
                },
            ))
        if imported:
            self.active_run_id = "demo:built-in"
            self.active_dataset = next(
                (name for name in imported if self.dataset_descriptors[name].get("entity") == "Particles"),
                imported[0],
            )
            self.active_view_key = "scene"
            self.active_tree_selection = ("view", "scene")
            self._refresh_project_tree()
            self._refresh_dataset_workspace()
            self._show_view("scene")

    def closeEvent(self, event) -> None:
        self.play_timer.stop()
        if self.import_worker is not None:
            self.import_worker.cancel()
        if self.workspace_worker is not None:
            self.workspace_worker.cancel()
        super().closeEvent(event)


def run() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    run()
