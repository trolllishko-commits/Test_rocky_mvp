from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from rocky_advanced.core.process_metrics import (
    mass_flow_rate,
    particle_plane_crossings,
    residence_times,
    segregation_profile,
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
            text = "" if pd.isna(value) else (f"{value:.7g}" if isinstance(value, (float, np.floating)) else str(value))
            widget.setItem(row_index, col_index, QTableWidgetItem(text))
    widget.resizeColumnsToContents()
    widget.setSortingEnabled(True)


class FlowAnalysisPage(QWidget):
    """Plane-crossing, mass-flow, residence-time and segregation analysis."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset: pd.DataFrame | None = None
        self.crossings_a: pd.DataFrame | None = None
        self.crossings_b: pd.DataFrame | None = None
        self.flow: pd.DataFrame | None = None
        self.rtd: pd.DataFrame | None = None
        self.segregation: pd.DataFrame | None = None

        root = QVBoxLayout(self)
        hint = QLabel(
            "Контрольные сечения заданы как плоскости, перпендикулярные выбранной оси "
            "X/Y/Z. Массовый расход рассчитывается по событиям пересечения частицами. "
            "RTD требует устойчивого ID, а сегрегация — столбца диаметра частиц."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#93c5fd;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(hint)

        form = QFormLayout()
        self.id_col = QComboBox()
        self.time_col = QComboBox()
        self.x_col = QComboBox()
        self.y_col = QComboBox()
        self.z_col = QComboBox()
        self.diameter_col = QComboBox()
        self.mass_col = QComboBox()
        self.mass_col.addItem("Постоянная масса частицы", None)
        self.mass_unit = QComboBox()
        self.mass_unit.addItem("Выберите единицы массы…", None)
        self.mass_unit.addItem("kg", 1.0)
        self.mass_unit.addItem("g", 1e-3)
        self.mass_unit.addItem("t", 1e3)
        self.mass_unit.setEnabled(False)
        self.mass_col.currentIndexChanged.connect(
            lambda index: self.mass_unit.setEnabled(index > 0)
        )
        self.axis = QComboBox()
        self.axis.addItems(["X", "Y", "Z"])
        self.direction = QComboBox()
        self.direction.addItem("Вдоль выбранной оси (+)", 1)
        self.direction.addItem("Против выбранной оси (−)", -1)
        self.plane_a = QDoubleSpinBox()
        self.plane_b = QDoubleSpinBox()
        for spin in (self.plane_a, self.plane_b):
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(6)
            spin.setValue(0.0)
        self.particle_mass = QDoubleSpinBox()
        self.particle_mass.setRange(0.0, 1e6)
        self.particle_mass.setDecimals(9)
        self.particle_mass.setValue(0.0)
        self.bin_width = QDoubleSpinBox()
        self.bin_width.setRange(1e-9, 1e9)
        self.bin_width.setDecimals(6)
        self.bin_width.setValue(0.1)
        self.length_unit = QComboBox()
        self.length_unit.addItem("Выберите единицы…", None)
        self.length_unit.addItem("m", 1.0)
        self.length_unit.addItem("mm", 1e-3)
        self.length_unit.addItem("cm", 1e-2)
        self.time_unit = QComboBox()
        self.time_unit.addItem("Выберите единицы…", None)
        self.time_unit.addItem("s", 1.0)
        self.time_unit.addItem("ms", 1e-3)
        self.time_unit.addItem("min", 60.0)

        form.addRow("ID частицы", self.id_col)
        form.addRow("Время", self.time_col)
        form.addRow("Координата X", self.x_col)
        form.addRow("Координата Y", self.y_col)
        form.addRow("Координата Z", self.z_col)
        form.addRow("Диаметр (для сегрегации)", self.diameter_col)
        form.addRow("Масса частицы (столбец)", self.mass_col)
        form.addRow("Единица массы столбца", self.mass_unit)
        form.addRow("Ось транспортирования", self.axis)
        form.addRow("Направление потока", self.direction)
        form.addRow("Положение сечения A", self.plane_a)
        form.addRow("Положение сечения B", self.plane_b)
        form.addRow("Масса одной частицы, кг", self.particle_mass)
        form.addRow("Ширина временного интервала, с", self.bin_width)
        form.addRow("Единица координат", self.length_unit)
        form.addRow("Единица времени", self.time_unit)
        root.addLayout(form)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Рассчитать поток, RTD и сегрегацию")
        self.calculate_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Экспорт…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.export_button)
        root.addLayout(actions)

        self.status = QLabel("Загрузите snapshots частиц.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-size:11pt;padding:10px;background:#19283c;border-radius:6px")
        root.addWidget(self.status)
        self.table = QTableWidget()
        root.addWidget(self.table, 1)

    def set_dataset(self, frame: pd.DataFrame | None) -> None:
        self.dataset = frame
        self.crossings_a = self.crossings_b = self.flow = self.rtd = self.segregation = None
        self.export_button.setEnabled(False)
        self.id_col.blockSignals(True)
        self.id_col.clear()
        if frame is not None:
            self.id_col.addItems([str(c) for c in frame.columns])
        self.id_col.blockSignals(False)
        numeric_names = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]
        for combo in (self.time_col, self.x_col, self.y_col, self.z_col):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(numeric_names)
            combo.blockSignals(False)
        self.diameter_col.blockSignals(True)
        self.diameter_col.clear()
        self.diameter_col.addItem("Не выбрано")
        self.diameter_col.addItems(numeric_names)
        self.diameter_col.blockSignals(False)
        self.mass_col.blockSignals(True)
        self.mass_col.clear()
        self.mass_col.addItem("Постоянная масса частицы", None)
        self.mass_col.addItems(numeric_names)
        self.mass_col.blockSignals(False)
        self.mass_unit.setEnabled(self.mass_col.currentIndex() > 0)
        if frame is None:
            self.status.setText("Нет активного набора данных.")
            self.table.clear()
            return
        preferred = (
            (self.id_col, ("particle_id", "particle id", "id")),
            (self.time_col, ("time_s", "time", "time (s)", "time_step", "timestep", "time step", "t")),
            (self.x_col, ("x", "coordinate : x", "coordinate_x")),
            (self.y_col, ("y", "coordinate : y", "coordinate_y")),
            (self.z_col, ("z", "coordinate : z", "coordinate_z")),
        )
        for combo, names in preferred:
            lookup = {combo.itemText(i).strip().lower(): i for i in range(combo.count())}
            for name in names:
                if name in lookup:
                    combo.setCurrentIndex(lookup[name])
                    break
        for i in range(self.diameter_col.count()):
            if any(k in self.diameter_col.itemText(i).lower() for k in ("diameter", "diam", "size")):
                self.diameter_col.setCurrentIndex(i)
                break
        self.status.setText(
            f"Набор: {len(frame):,} строк. Для потока и RTD требуется стабильный ID частицы; "
            "проверьте единицы координат и времени."
        )

    def calculate(self) -> None:
        if self.dataset is None:
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте snapshots частиц.")
            return
        try:
            length_factor = self.length_unit.currentData()
            time_factor = self.time_unit.currentData()
            if length_factor is None or time_factor is None:
                raise ValueError(
                    "Укажите единицы координат и времени по настройкам исходной модели. "
                    "Программа не определяет их автоматически по названию столбцов."
                )
            length_factor = float(length_factor)
            time_factor = float(time_factor)
            source_frame = self.dataset
            mass_column = self.mass_col.currentText() if self.mass_col.currentIndex() > 0 else None
            if mass_column is None and self.particle_mass.value() <= 0:
                raise ValueError(
                    "Введите положительную массу одной частицы в кг или выберите столбец массы."
                )
            if mass_column is not None:
                mass_factor = self.mass_unit.currentData()
                if mass_factor is None:
                    raise ValueError("Укажите единицу массы для выбранного столбца массы.")
                source_frame = self.dataset.copy()
                source_frame["_mass_kg"] = (
                    pd.to_numeric(source_frame[mass_column], errors="coerce")
                    * float(mass_factor)
                )
            axis_index = {"X": 0, "Y": 1, "Z": 2}[self.axis.currentText()]
            normal = np.zeros(3, dtype=float)
            normal[axis_index] = 1.0
            point_a = np.zeros(3, dtype=float)
            point_b = np.zeros(3, dtype=float)
            point_a[axis_index] = self.plane_a.value() * length_factor
            point_b[axis_index] = self.plane_b.value() * length_factor
            coordinates = (self.x_col.currentText(), self.y_col.currentText(), self.z_col.currentText())
            base_args = (
                source_frame, self.id_col.currentText(), self.time_col.currentText(),
                *coordinates,
            )
            options = {
                "plane_normal": normal,
                "length_unit_to_m": length_factor,
                "time_unit_to_s": time_factor,
                "particle_mass_kg": self.particle_mass.value(),
            }
            if mass_column is not None:
                options.pop("particle_mass_kg")
                options["mass_col"] = "_mass_kg"
            self.crossings_a = particle_plane_crossings(
                *base_args, plane_point=point_a, **options
            )
            self.crossings_b = particle_plane_crossings(
                *base_args, plane_point=point_b, **options
            )
            self.flow = mass_flow_rate(
                self.crossings_a,
                bin_width_s=self.bin_width.value(),
                direction=int(self.direction.currentData()),
            )
            self.rtd = residence_times(
                self.crossings_a, self.crossings_b, self.id_col.currentText(),
                inlet_direction=int(self.direction.currentData()),
                outlet_direction=int(self.direction.currentData()),
            )
            self.segregation = pd.DataFrame()
            segregation_metrics = None
            if self.diameter_col.currentIndex() > 0:
                coordinate_col = coordinates[axis_index]
                self.segregation, segregation_metrics = segregation_profile(
                    self.dataset,
                    position_col=coordinate_col,
                    diameter_col=self.diameter_col.currentText(),
                    bins=20,
                )

            mean_flow = (
                float(self.flow["mass_flow_kg_s"].mean()) if len(self.flow) else float("nan")
            )
            mean_rtd = (
                float(self.rtd["residence_time_s"].mean()) if len(self.rtd) else float("nan")
            )
            direction_label = (
                "вдоль оси" if int(self.direction.currentData()) > 0 else "против оси"
            )
            summary = (
                f"Пересечений A: {len(self.crossings_a):,}    "
                f"Пересечений B: {len(self.crossings_b):,}    "
                f"Пар для RTD: {len(self.rtd):,}\n"
                f"Средний массовый расход ({direction_label}): {mean_flow:.6g} кг/с    "
                f"Среднее время пребывания: {mean_rtd:.6g} с"
            )
            if segregation_metrics is not None:
                summary += (
                    f"\nИндекс пространственной неоднородности среднего диаметра: "
                    f"{segregation_metrics['segregation_index_pct']:.4g}% "
                    "(определение приведено в документации приложения)."
                )
            self.status.setText(summary)
            if len(self.flow):
                _fill_table(self.table, self.flow)
            elif len(self.rtd):
                _fill_table(self.table, self.rtd)
            elif len(self.segregation):
                _fill_table(self.table, self.segregation)
            else:
                self.table.clear()
            self.export_button.setEnabled(True)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка анализа потоков", str(exc))

    def export_results(self) -> None:
        if self.crossings_a is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт анализа потоков", "flow_analysis.xlsx", "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                self.crossings_a.to_excel(writer, sheet_name="Section A", index=False)
                if self.crossings_b is not None:
                    self.crossings_b.to_excel(writer, sheet_name="Section B", index=False)
                if self.flow is not None:
                    self.flow.to_excel(writer, sheet_name="Mass flow", index=False)
                if self.rtd is not None:
                    self.rtd.to_excel(writer, sheet_name="RTD", index=False)
                if self.segregation is not None and len(self.segregation):
                    self.segregation.to_excel(writer, sheet_name="Segregation", index=False)
            QMessageBox.information(self, "Экспорт", f"Результаты сохранены:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
