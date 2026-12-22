from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget, QTreeWidget, QTreeWidgetItem,
    QGroupBox, QGridLayout, QMenu, QLineEdit,
)

from rocky_advanced.core.field_catalog import (
    group_fields, is_particle_id_candidate, is_physical_time_candidate,
    coordinate_axis, preferred_particle_field, validate_particle_id_field,
)
from rocky_advanced.core.particle_analysis import (
    derive_particle_kinematics,
    directional_transport_metrics,
    summarize_trajectories,
)


def _fill_table(widget: QTableWidget, frame: pd.DataFrame, max_rows: int = 1500) -> None:
    view = frame.head(max_rows)
    widget.setSortingEnabled(False)
    widget.clear()
    widget.setRowCount(len(view))
    widget.setColumnCount(len(view.columns))
    widget.setHorizontalHeaderLabels([str(c) for c in view.columns])
    for row_index, row in enumerate(view.itertuples(index=False, name=None)):
        for col_index, value in enumerate(row):
            if pd.isna(value):
                text = ""
            elif isinstance(value, (float, np.floating)):
                text = f"{value:.7g}"
            else:
                text = str(value)
            widget.setItem(row_index, col_index, QTableWidgetItem(text))
    widget.resizeColumnsToContents()
    widget.setSortingEnabled(True)


def _set_preferred(combo: QComboBox, preferred: tuple[str, ...]) -> None:
    choices = {combo.itemText(i).strip().lower(): i for i in range(combo.count())}
    for candidate in preferred:
        if candidate.lower() in choices:
            combo.setCurrentIndex(choices[candidate.lower()])
            return


def _make_axis_spin(value: float = 0.0) -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setRange(-1e6, 1e6)
    widget.setDecimals(6)
    widget.setValue(value)
    widget.setSingleStep(0.1)
    return widget


class ParticleAnalysisPage(QWidget):
    """Particle trajectories with a semantic, grouped field browser."""

    ROLE_LABELS = {
        "id": "Идентификатор частицы", "time": "Физическое время",
        "x": "Координата X", "y": "Координата Y", "z": "Координата Z",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset: pd.DataFrame | None = None
        self.derived: pd.DataFrame | None = None
        self.summary: pd.DataFrame | None = None
        self.field_roles = {key: None for key in self.ROLE_LABELS}
        self.id_is_valid = False

        root = QVBoxLayout(self)
        self.hint = QLabel(
            "Для траекторий нужен устойчивый ID, уникальный внутри каждого снимка "
            "и повторяющийся между моментами времени. particle_index — локальный индекс снимка."
        )
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#fbbf24;padding:8px;background:#282c35;border-radius:6px")
        root.addWidget(self.hint)

        mapping_box = QGroupBox("Поля исходного набора")
        mapping_layout = QHBoxLayout(mapping_box)
        self.field_tree = QTreeWidget()
        self.field_tree.setHeaderLabels(["Поле", "Тип", "Смысл"])
        self.field_tree.setMinimumWidth(420)
        self.field_tree.setAlternatingRowColors(True)
        self.field_tree.setUniformRowHeights(True)
        self.field_tree.itemSelectionChanged.connect(self._update_assignment_action)
        self.field_tree.itemDoubleClicked.connect(self._assign_detected_role)
        mapping_layout.addWidget(self.field_tree, 3)

        mapping_side = QVBoxLayout()
        self.assignment_button = QPushButton("Назначить роль выбранному полю…")
        self.assignment_button.clicked.connect(self._show_assignment_menu)
        self.assignment_button.setEnabled(False)
        mapping_side.addWidget(self.assignment_button)
        self.role_values = {}
        role_grid = QGridLayout()
        for row, (role, title) in enumerate(self.ROLE_LABELS.items()):
            role_grid.addWidget(QLabel(title), row, 0)
            value = QLabel("не назначено")
            value.setWordWrap(True)
            value.setStyleSheet("color:#93c5fd")
            self.role_values[role] = value
            role_grid.addWidget(value, row, 1)
        mapping_side.addLayout(role_grid)
        mapping_side.addStretch(1)
        help_label = QLabel(
            "Поля сгруппированы по назначению. Двойной щелчок назначает распознанную роль; "
            "либо выберите роль через кнопку. Неподходящие поля недоступны."
        )
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color:#94a3b8")
        mapping_side.addWidget(help_label)
        mapping_layout.addLayout(mapping_side, 2)
        root.addWidget(mapping_box, 2)

        settings_box = QGroupBox("Единицы и направления")
        settings_layout = QFormLayout(settings_box)
        self.length_unit = QComboBox()
        self.length_unit.addItem("Выберите единицы длины…", None)
        self.length_unit.addItem("m", 1.0)
        self.length_unit.addItem("mm", 1e-3)
        self.length_unit.addItem("cm", 1e-2)
        self.time_unit = QComboBox()
        self.time_unit.addItem("Выберите единицы времени…", None)
        self.time_unit.addItem("s", 1.0)
        self.time_unit.addItem("ms", 1e-3)
        self.time_unit.addItem("min", 60.0)
        self.transport_axis = [
            _spin for _spin in (_make_axis_spin(1.0), _make_axis_spin(), _make_axis_spin())
        ]
        self.lateral_axis = [_make_axis_spin(), _make_axis_spin(1.0), _make_axis_spin()]
        transport_row, lateral_row = QHBoxLayout(), QHBoxLayout()
        for label, widget in zip("XYZ", self.transport_axis):
            transport_row.addWidget(QLabel(label))
            transport_row.addWidget(widget)
        for label, widget in zip("XYZ", self.lateral_axis):
            lateral_row.addWidget(QLabel(label))
            lateral_row.addWidget(widget)
        settings_layout.addRow("Единица координат", self.length_unit)
        settings_layout.addRow("Единица времени", self.time_unit)
        settings_layout.addRow("Ось транспортирования u", transport_row)
        settings_layout.addRow("Поперечная ось v", lateral_row)
        self.particle_id_input = QLineEdit()
        self.particle_id_input.setPlaceholderText("Введите particle_id для траектории")
        self.particle_id_input.returnPressed.connect(self._plot_selected_particle)
        plot_button = QPushButton("Показать")
        plot_button.clicked.connect(self._plot_selected_particle)
        particle_row = QHBoxLayout()
        particle_row.addWidget(self.particle_id_input, 1)
        particle_row.addWidget(plot_button)
        settings_layout.addRow("Частица", particle_row)
        root.addWidget(settings_box)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Рассчитать кинематику")
        self.calculate_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Экспорт расчёта…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.export_button)
        actions.addStretch()
        root.addLayout(actions)

        self.metrics_label = QLabel("Загрузите временные снимки частиц.")
        self.metrics_label.setWordWrap(True)
        self.metrics_label.setStyleSheet("font-size:12pt;padding:10px;background:#19283c;border-radius:6px")
        root.addWidget(self.metrics_label)

        splitter = QSplitter(Qt.Vertical)
        self.path_plot = pg.PlotWidget()
        self.path_plot.setBackground("#172438")
        self.path_plot.showGrid(x=True, y=True, alpha=0.25)
        self.path_plot.setLabel("bottom", "Координата X, м")
        self.path_plot.setLabel("left", "Координата Y, м")
        self.path_plot.setTitle("Траектория выбранной частицы")
        splitter.addWidget(self.path_plot)
        table_splitter = QSplitter(Qt.Horizontal)
        self.table, self.summary_table = QTableWidget(), QTableWidget()
        table_splitter.addWidget(self.table)
        table_splitter.addWidget(self.summary_table)
        table_splitter.setSizes([650, 400])
        splitter.addWidget(table_splitter)
        splitter.setSizes([350, 300])
        root.addWidget(splitter, 3)

    def _selected_field(self):
        selected = self.field_tree.selectedItems()
        return selected[0].data(0, Qt.UserRole) if selected else None

    def _can_assign(self, role, name):
        if self.dataset is None or name not in self.dataset.columns:
            return False
        series = self.dataset[name]
        if role == "id":
            return is_particle_id_candidate(name, series)
        if role == "time":
            return is_physical_time_candidate(name) and pd.api.types.is_numeric_dtype(series.dtype)
        return role in {"x", "y", "z"} and pd.api.types.is_numeric_dtype(series.dtype)

    def _show_assignment_menu(self):
        name = self._selected_field()
        if name is None:
            return
        menu = QMenu(self)
        for role, title in self.ROLE_LABELS.items():
            action = menu.addAction(title)
            action.setEnabled(self._can_assign(role, name))
            action.triggered.connect(
                lambda _checked=False, selected_role=role, selected_name=name:
                    self._assign_field(selected_role, selected_name)
            )
        menu.exec(self.assignment_button.mapToGlobal(
            self.assignment_button.rect().bottomLeft()
        ))

    def _assign_detected_role(self, item, _column):
        name = item.data(0, Qt.UserRole)
        if not name or self.dataset is None:
            return
        role = (
            "id" if is_particle_id_candidate(name, self.dataset[name])
            else "time" if is_physical_time_candidate(name)
            else coordinate_axis(name)
        )
        if role and self._can_assign(role, name):
            self._assign_field(role, name)

    def _assign_field(self, role, name):
        if not self._can_assign(role, name):
            QMessageBox.information(
                self, "Несовместимое поле",
                f"Поле «{name}» не подходит для роли «{self.ROLE_LABELS[role]}».",
            )
            return
        self.field_roles[role] = name
        self._refresh_role_labels()
        self.derived = self.summary = None
        self.export_button.setEnabled(False)
        self._validate_current_id()

    def _validate_current_id(self):
        id_name = self.field_roles.get("id")
        time_name = self.field_roles.get("time")
        if self.dataset is None or not id_name or not time_name:
            self.id_is_valid = False
            self.hint.setText("Назначьте устойчивый ID и физическое время.")
            return
        self.id_is_valid, reason = validate_particle_id_field(self.dataset, id_name, time_name)
        self.hint.setText(reason)

    def _update_assignment_action(self):
        self.assignment_button.setEnabled(self._selected_field() is not None)

    def _refresh_role_labels(self):
        for role, label in self.role_values.items():
            label.setText(self.field_roles.get(role) or "не назначено")

    def _populate_field_tree(self):
        self.field_tree.clear()
        if self.dataset is None:
            return
        for group, fields in group_fields(self.dataset).items():
            category = QTreeWidgetItem([group, "", ""])
            category.setFlags(category.flags() & ~Qt.ItemIsSelectable)
            self.field_tree.addTopLevelItem(category)
            for name, dtype, description in fields:
                item = QTreeWidgetItem([name, dtype, description])
                item.setData(0, Qt.UserRole, name)
                item.setToolTip(0, description)
                category.addChild(item)
            category.setExpanded(group in {"Идентификаторы", "Время", "Координаты"})
        self.field_tree.resizeColumnToContents(0)
        self.field_tree.resizeColumnToContents(1)

    def set_dataset(self, frame):
        self.dataset = frame
        self.derived = self.summary = None
        self.field_roles = {key: None for key in self.ROLE_LABELS}
        self.id_is_valid = False
        self.particle_id_input.clear()
        self.export_button.setEnabled(False)
        self._populate_field_tree()
        if frame is None:
            self.metrics_label.setText("Нет активного набора частиц.")
            self.hint.setText("Импортируйте временные снимки частиц с координатами.")
            self.table.clear()
            self.summary_table.clear()
            self.path_plot.clear()
            self._refresh_role_labels()
            return
        for role in self.ROLE_LABELS:
            preferred = preferred_particle_field(frame, role)
            if preferred:
                self.field_roles[role] = preferred
        self._refresh_role_labels()
        self._validate_current_id()
        self.metrics_label.setText(
            f"Записей: {len(frame):,}; полей: {len(frame.columns):,}. "
            f"ID для траекторий: {'проверен' if self.id_is_valid else 'не подтверждён'}."
        )
        self.table.clear()
        self.summary_table.clear()

    def calculate(self):
        if self.dataset is None:
            QMessageBox.information(self, "Нет данных", "Сначала откройте экспорт Rocky.")
            return
        required = ("id", "time", "x", "y", "z")
        missing = [self.ROLE_LABELS[role] for role in required if not self.field_roles.get(role)]
        if missing:
            QMessageBox.information(self, "Не назначены поля", "Назначьте:\n" + "\n".join(missing))
            return
        self._validate_current_id()
        if not self.id_is_valid:
            QMessageBox.warning(self, "Невозможно построить траектории", self.hint.text())
            return
        try:
            length_factor, time_factor = self.length_unit.currentData(), self.time_unit.currentData()
            if length_factor is None or time_factor is None:
                raise ValueError("Укажите подтверждённые единицы длины и времени.")
            id_name, time_name = self.field_roles["id"], self.field_roles["time"]
            x_name, y_name, z_name = self.field_roles["x"], self.field_roles["y"], self.field_roles["z"]
            self.derived = derive_particle_kinematics(
                self.dataset, id_name, time_name, x_name, y_name, z_name,
                length_unit_to_m=float(length_factor), time_unit_to_s=float(time_factor),
            )
            self.summary = summarize_trajectories(
                self.derived, id_name, time_col=time_name, x_col=x_name,
                y_col=y_name, z_col=z_name,
                length_unit_to_m=float(length_factor), time_unit_to_s=float(time_factor),
            )
            metrics = directional_transport_metrics(
                self.derived,
                transport_axis=[widget.value() for widget in self.transport_axis],
                lateral_axis=[widget.value() for widget in self.lateral_axis],
            )
            self.metrics_label.setText(
                f"Частиц с данными: {self.derived[id_name].nunique():,}; "
                f"интервалов скорости: {metrics['samples']:,}\n"
                f"Средняя скорость вдоль u: {metrics['mean_transport_velocity_m_s']:.6g} м/с; "
                f"поперёк v: {metrics['mean_lateral_velocity_m_s']:.6g} м/с; "
                f"модуль: {metrics['mean_speed_m_s']:.6g} м/с; RMS: {metrics['rms_speed_m_s']:.6g} м/с"
            )
            _fill_table(self.table, self.derived)
            _fill_table(self.summary_table, self.summary)
            self.export_button.setEnabled(True)
            self._plot_selected_particle()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка анализа частиц", str(exc))

    def _plot_selected_particle(self):
        if self.derived is None or self.derived.empty:
            return
        id_name, x_name, y_name = (
            self.field_roles.get("id"), self.field_roles.get("x"), self.field_roles.get("y")
        )
        selected_id = self.particle_id_input.text().strip()
        if not id_name or not x_name or not y_name or not selected_id:
            return
        values = self.derived[id_name].astype("string").str.strip()
        group = self.derived[values == selected_id]
        if group.empty:
            QMessageBox.information(self, "Частица не найдена", f"ID «{selected_id}» отсутствует.")
            return
        factor = float(self.length_unit.currentData())
        self.path_plot.clear()
        self.path_plot.plot(
            pd.to_numeric(group[x_name], errors="coerce").to_numpy(dtype=float) * factor,
            pd.to_numeric(group[y_name], errors="coerce").to_numpy(dtype=float) * factor,
            pen=pg.mkPen("#60a5fa", width=2), symbol="o", symbolSize=4,
        )
        self.path_plot.setTitle(f"Траектория частицы {selected_id}")

    def export_results(self):
        if self.derived is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт кинематики", "particle_kinematics.xlsx",
            "Excel (*.xlsx);;CSV (*.csv)",
        )
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                self.derived.to_csv(path, index=False, encoding="utf-8-sig")
            else:
                with pd.ExcelWriter(path, engine="openpyxl") as writer:
                    self.derived.to_excel(writer, sheet_name="Kinematics", index=False)
                    if self.summary is not None:
                        self.summary.to_excel(writer, sheet_name="Trajectory summary", index=False)
            QMessageBox.information(self, "Экспорт", f"Результаты сохранены:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))


class VibrationAnalysisPage(QWidget):
    """FFT-based screen or geometry motion analysis."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset: pd.DataFrame | None = None
        self.result: dict | None = None

        root = QVBoxLayout(self)
        hint = QLabel(
            "Выберите временной ряд перемещения точки короба, сита или геометрии. "
            "FFT предполагает равномерную временную дискретизацию; при нарушении "
            "условия приложение сообщит об этом, а не выдаст некорректную частоту."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#93c5fd;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(hint)

        form = QFormLayout()
        self.time_col = QComboBox()
        self.displacement_col = QComboBox()
        self.time_unit = QComboBox()
        self.time_unit.addItem("Выберите единицы…", None)
        self.time_unit.addItem("s", 1.0)
        self.time_unit.addItem("ms", 1e-3)
        self.time_unit.addItem("min", 60.0)
        self.length_unit = QComboBox()
        self.length_unit.addItem("Выберите единицы…", None)
        self.length_unit.addItem("m", 1.0)
        self.length_unit.addItem("mm", 1e-3)
        self.length_unit.addItem("cm", 1e-2)
        form.addRow("Время", self.time_col)
        form.addRow("Перемещение по выбранной оси", self.displacement_col)
        form.addRow("Единица времени", self.time_unit)
        form.addRow("Единица перемещения", self.length_unit)
        root.addLayout(form)

        row = QHBoxLayout()
        self.calculate_button = QPushButton("Выполнить частотный анализ")
        self.calculate_button.clicked.connect(self.calculate)
        row.addWidget(self.calculate_button)
        row.addStretch()
        root.addLayout(row)

        self.result_label = QLabel("Ожидание данных.")
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("font-size:12pt;padding:10px;background:#19283c;border-radius:6px")
        root.addWidget(self.result_label)

        splitter = QSplitter(Qt.Vertical)
        self.signal_plot = pg.PlotWidget()
        self.signal_plot.setBackground("#172438")
        self.signal_plot.showGrid(x=True, y=True, alpha=0.25)
        self.signal_plot.setLabel("bottom", "Время, с")
        self.signal_plot.setLabel("left", "Перемещение, м")
        self.signal_plot.setTitle("Исходный временной ряд")
        splitter.addWidget(self.signal_plot)
        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setBackground("#172438")
        self.spectrum_plot.showGrid(x=True, y=True, alpha=0.25)
        self.spectrum_plot.setLabel("bottom", "Частота, Гц")
        self.spectrum_plot.setLabel("left", "Амплитуда, м")
        self.spectrum_plot.setTitle("Односторонний амплитудный спектр")
        splitter.addWidget(self.spectrum_plot)
        splitter.setSizes([250, 250])
        root.addWidget(splitter, 1)

    def set_dataset(self, frame: pd.DataFrame | None) -> None:
        self.dataset = frame
        self.result = None
        numeric_cols = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]
        for combo in (self.time_col, self.displacement_col):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(numeric_cols)
            combo.blockSignals(False)
        if frame is None:
            self.result_label.setText("Нет активного набора данных.")
            self.signal_plot.clear()
            self.spectrum_plot.clear()
            return
        _set_preferred(self.time_col, ("time_s", "time", "time (s)", "simulation time", "t"))
        preferred = next(
            (c for c in numeric_cols if any(k in c.lower() for k in ("displacement", "coordinate", "position"))
             or c.strip().lower() in {"x", "y", "z"}),
            None,
        )
        if preferred is None:
            preferred = next(
                (c for c in numeric_cols if c != self.time_col.currentText()),
                None,
            )
        if preferred is not None:
            self.displacement_col.setCurrentText(preferred)
        self.result_label.setText(
            f"Набор: {len(frame):,} строк. Выберите временной ряд перемещения."
        )

    def calculate(self) -> None:
        if self.dataset is None:
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте временной ряд.")
            return
        from rocky_advanced.core.particle_analysis import vibration_spectrum_metrics
        try:
            t = pd.to_numeric(self.dataset[self.time_col.currentText()], errors="coerce").to_numpy(dtype=float)
            x = pd.to_numeric(self.dataset[self.displacement_col.currentText()], errors="coerce").to_numpy(dtype=float)
            time_factor = self.time_unit.currentData()
            length_factor = self.length_unit.currentData()
            if time_factor is None or length_factor is None:
                raise ValueError(
                    "Укажите единицы временного ряда и перемещения по настройкам исходной модели. "
                    "Программа не определяет их автоматически по названию столбцов."
                )
            time_factor = float(time_factor)
            length_factor = float(length_factor)
            self.result = vibration_spectrum_metrics(
                t, x, time_unit_to_s=time_factor, length_unit_to_m=length_factor
            )
            mask = np.isfinite(t) & np.isfinite(x)
            ts = t[mask] * time_factor
            xs = x[mask] * length_factor
            order = np.argsort(ts)
            ts, xs = ts[order], xs[order]
            signal = xs - xs.mean()
            window = np.hanning(len(signal))
            fft_values = np.fft.rfft(signal * window)
            frequencies = np.fft.rfftfreq(len(signal), d=float(np.median(np.diff(ts))))
            amplitudes = 2.0 * np.abs(fft_values) / max(float(window.sum()), np.finfo(float).eps)
            if len(amplitudes):
                amplitudes[0] = 0.0
            self.signal_plot.clear()
            self.signal_plot.plot(ts, xs, pen=pg.mkPen("#60a5fa", width=2))
            self.spectrum_plot.clear()
            self.spectrum_plot.plot(frequencies, amplitudes, pen=pg.mkPen("#34d399", width=2))
            r = self.result
            self.result_label.setText(
                f"Доминирующая частота: {r['dominant_frequency_hz']:.6g} Гц    "
                f"Амплитуда: {r['displacement_amplitude_m']:.6g} м    "
                f"Ускорение: {r['peak_acceleration_m_s2']:.6g} м/с²\n"
                f"Коэффициент динамичности K = A·(2πf)²/g: "
                f"{r['dynamic_coefficient']:.6g}    "
                f"RMS перемещения: {r['displacement_rms_m']:.6g} м    "
                f"Разброс шага дискретизации: {r['sampling_jitter_pct']:.3g}%"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка частотного анализа", str(exc))
