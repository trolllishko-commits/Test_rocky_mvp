from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QStackedWidget, QTableView, QVBoxLayout, QWidget,
)

from rocky_advanced.core.spatial_selection import SpatialSelection
from rocky_advanced.ui.data_model import DataFrameTableModel


def _spin(value: float = 0.0, minimum: float = -1e12, maximum: float = 1e12) -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setDecimals(8)
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    widget.setSingleStep(0.1)
    return widget


def _coordinate_default(columns: list[str], axis: str) -> str | None:
    options = {
        axis.lower(),
        f"coordinate : {axis.lower()}",
        f"coordinate_{axis.lower()}",
        f"{axis.lower()}_m",
        f"position_{axis.lower()}",
    }
    return next((column for column in columns if column.strip().lower() in options), None)


class SpatialSelectionPage(QWidget):
    """Build, save, and apply reusable geometric ROIs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None
        self.selection: SpatialSelection | None = None
        self.selected_frame = pd.DataFrame()

        root = QVBoxLayout(self)
        root.addWidget(QLabel("Название выборки"))
        self.name_edit = QLineEdit("Spatial ROI")
        root.addWidget(self.name_edit)

        coords = QGroupBox("Координатные поля")
        coord_form = QFormLayout(coords)
        self.x_col, self.y_col, self.z_col = QComboBox(), QComboBox(), QComboBox()
        coord_form.addRow("X", self.x_col)
        coord_form.addRow("Y", self.y_col)
        coord_form.addRow("Z", self.z_col)
        root.addWidget(coords)

        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("Геометрия"))
        self.kind = QComboBox()
        self.kind.addItem("Параллелепипед", "box")
        self.kind.addItem("Сфера", "sphere")
        self.kind.addItem("Цилиндр", "cylinder")
        self.kind.addItem("Полупространство плоскости", "plane")
        self.kind.currentIndexChanged.connect(self._shape_changed)
        shape_row.addWidget(self.kind, 1)
        root.addLayout(shape_row)

        self.stack = QStackedWidget()
        self._build_box_page()
        self._build_sphere_page()
        self._build_cylinder_page()
        self._build_plane_page()
        root.addWidget(self.stack)

        buttons = QHBoxLayout()
        calculate = QPushButton("Применить выборку")
        calculate.clicked.connect(self.calculate)
        save = QPushButton("Сохранить ROI…")
        save.clicked.connect(self.save_selection)
        load = QPushButton("Загрузить ROI…")
        load.clicked.connect(self.load_selection)
        export = QPushButton("Экспорт выбранного…")
        export.clicked.connect(self.export_selected)
        buttons.addWidget(calculate)
        buttons.addWidget(save)
        buttons.addWidget(load)
        buttons.addWidget(export)
        root.addLayout(buttons)

        self.summary = QLabel("Загрузите пространственные данные с координатами X/Y/Z.")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("font-size:11pt;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(self.summary)

        self.table = QTableView()
        self.model = DataFrameTableModel()
        self.table.setModel(self.model)
        root.addWidget(self.table, 1)

    def _build_box_page(self) -> None:
        page = QWidget()
        form = QFormLayout(page)
        self.box_lower = [_spin() for _ in range(3)]
        self.box_upper = [_spin(1.0) for _ in range(3)]
        for axis, lower, upper in zip("XYZ", self.box_lower, self.box_upper):
            row = QHBoxLayout()
            row.addWidget(QLabel("От"))
            row.addWidget(lower)
            row.addWidget(QLabel("до"))
            row.addWidget(upper)
            form.addRow(axis, row)
        self.stack.addWidget(page)

    def _build_sphere_page(self) -> None:
        page = QWidget()
        form = QFormLayout(page)
        self.sphere_center = [_spin() for _ in range(3)]
        self.sphere_radius = _spin(1.0, 1e-12, 1e12)
        for axis, value in zip("XYZ", self.sphere_center):
            form.addRow(f"Центр {axis}", value)
        form.addRow("Радиус", self.sphere_radius)
        self.stack.addWidget(page)

    def _build_cylinder_page(self) -> None:
        page = QWidget()
        form = QFormLayout(page)
        self.cylinder_origin = [_spin() for _ in range(3)]
        self.cylinder_axis = [_spin(0.0) for _ in range(3)]
        self.cylinder_axis[2].setValue(1.0)
        self.cylinder_radius = _spin(1.0, 1e-12, 1e12)
        self.cylinder_min = _spin(-1.0)
        self.cylinder_max = _spin(1.0)
        for axis, value in zip("XYZ", self.cylinder_origin):
            form.addRow(f"Точка оси {axis}", value)
        for axis, value in zip("XYZ", self.cylinder_axis):
            form.addRow(f"Направление оси {axis}", value)
        form.addRow("Радиус", self.cylinder_radius)
        form.addRow("Минимальная координата вдоль оси", self.cylinder_min)
        form.addRow("Максимальная координата вдоль оси", self.cylinder_max)
        self.stack.addWidget(page)

    def _build_plane_page(self) -> None:
        page = QWidget()
        form = QFormLayout(page)
        self.plane_origin = [_spin() for _ in range(3)]
        self.plane_normal = [_spin(0.0) for _ in range(3)]
        self.plane_normal[0].setValue(1.0)
        self.plane_side = QComboBox()
        self.plane_side.addItem("Положительная сторона", "positive")
        self.plane_side.addItem("Отрицательная сторона", "negative")
        for axis, value in zip("XYZ", self.plane_origin):
            form.addRow(f"Точка плоскости {axis}", value)
        for axis, value in zip("XYZ", self.plane_normal):
            form.addRow(f"Нормаль {axis}", value)
        form.addRow("Выбрать сторону", self.plane_side)
        self.stack.addWidget(page)

    def _shape_changed(self, index: int) -> None:
        self.stack.setCurrentIndex(index)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.frame = frame
        self.selection = None
        self.selected_frame = pd.DataFrame()
        names = [] if frame is None else [
            str(column) for column in frame.select_dtypes(include="number").columns
        ]
        for combo, axis in ((self.x_col, "x"), (self.y_col, "y"), (self.z_col, "z")):
            combo.clear()
            combo.addItems(names)
            preferred = _coordinate_default(names, axis)
            if preferred:
                combo.setCurrentText(preferred)
        self.model.set_frame(None)
        if frame is None:
            self.summary.setText("Нет активного набора.")
        else:
            self.summary.setText(
                f"Исходный набор: {len(frame):,} строк. "
                "Выберите геометрию, координатные поля и параметры ROI."
            )

    def _make_selection(self) -> SpatialSelection:
        if self.frame is None:
            raise ValueError("Нет активного набора данных")
        columns = [self.x_col.currentText(), self.y_col.currentText(), self.z_col.currentText()]
        if any(not value for value in columns):
            raise ValueError("Выберите три координатных поля")
        kind = str(self.kind.currentData())
        if kind == "box":
            parameters = {
                "lower": [widget.value() for widget in self.box_lower],
                "upper": [widget.value() for widget in self.box_upper],
            }
        elif kind == "sphere":
            parameters = {
                "center": [widget.value() for widget in self.sphere_center],
                "radius": self.sphere_radius.value(),
            }
        elif kind == "cylinder":
            parameters = {
                "origin": [widget.value() for widget in self.cylinder_origin],
                "axis": [widget.value() for widget in self.cylinder_axis],
                "radius": self.cylinder_radius.value(),
                "axial_min": self.cylinder_min.value(),
                "axial_max": self.cylinder_max.value(),
            }
        else:
            parameters = {
                "origin": [widget.value() for widget in self.plane_origin],
                "normal": [widget.value() for widget in self.plane_normal],
                "side": str(self.plane_side.currentData()),
            }
        selection = SpatialSelection(
            name=self.name_edit.text().strip() or "Spatial ROI",
            kind=kind,
            coordinate_columns=columns,
            parameters=parameters,
        )
        selection.validate(self.frame)
        return selection

    def calculate(self) -> None:
        if self.frame is None:
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте набор данных.")
            return
        try:
            self.selection = self._make_selection()
            self.selected_frame = self.selection.apply(self.frame)
            count = len(self.selected_frame)
            total = len(self.frame)
            fraction = count / total * 100.0 if total else 0.0
            self.model.set_frame(self.selected_frame.head(5000))
            self.summary.setText(
                f"ROI: {self.selection.name}. Выбрано {count:,} из {total:,} строк ({fraction:.3f}%). "
                f"Тип геометрии: {self.selection.kind}. "
                f"В таблице показано не более 5 000 строк; исходные данные не изменены."
            )
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка пространственной выборки", str(exc))

    def save_selection(self) -> None:
        try:
            selection = self.selection or self._make_selection()
            path, _ = QFileDialog.getSaveFileName(
                self, "Сохранить геометрическую выборку", "spatial_roi.json", "JSON (*.json)"
            )
            if not path:
                return
            Path(path).write_text(
                json.dumps(selection.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.summary.setText(f"Шаблон ROI сохранён: {path}")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка сохранения ROI", str(exc))

    def load_selection(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить геометрическую выборку", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            selection = SpatialSelection.from_dict(data)
            if self.frame is None:
                raise ValueError("Сначала загрузите набор данных")
            selection.validate(self.frame)
            self.name_edit.setText(selection.name)
            for combo, column in zip(
                (self.x_col, self.y_col, self.z_col), selection.coordinate_columns
            ):
                combo.setCurrentText(column)
            index = self.kind.findData(selection.kind)
            self.kind.setCurrentIndex(index)
            p = selection.parameters
            if selection.kind == "box":
                for widget, value in zip(self.box_lower, p["lower"]):
                    widget.setValue(value)
                for widget, value in zip(self.box_upper, p["upper"]):
                    widget.setValue(value)
            elif selection.kind == "sphere":
                for widget, value in zip(self.sphere_center, p["center"]):
                    widget.setValue(value)
                self.sphere_radius.setValue(p["radius"])
            elif selection.kind == "cylinder":
                for widget, value in zip(self.cylinder_origin, p["origin"]):
                    widget.setValue(value)
                for widget, value in zip(self.cylinder_axis, p["axis"]):
                    widget.setValue(value)
                self.cylinder_radius.setValue(p["radius"])
                self.cylinder_min.setValue(p["axial_min"])
                self.cylinder_max.setValue(p["axial_max"])
            elif selection.kind == "plane":
                for widget, value in zip(self.plane_origin, p["origin"]):
                    widget.setValue(value)
                for widget, value in zip(self.plane_normal, p["normal"]):
                    widget.setValue(value)
                self.plane_side.setCurrentIndex(
                    self.plane_side.findData(p.get("side", "positive"))
                )
            self.selection = selection
            self.calculate()
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка загрузки ROI", str(exc))

    def export_selected(self) -> None:
        if self.selection is None or self.selected_frame is None:
            QMessageBox.information(self, "Нет выборки", "Сначала примените геометрическую выборку.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт выбранных строк", "spatial_selection.csv",
            "CSV (*.csv);;Excel (*.xlsx);;Parquet (*.parquet)",
        )
        if not path:
            return
        try:
            suffix = Path(path).suffix.lower()
            if suffix == ".xlsx":
                self.selected_frame.to_excel(path, index=False)
            elif suffix == ".parquet":
                self.selected_frame.to_parquet(path, index=False)
            else:
                self.selected_frame.to_csv(path, index=False, encoding="utf-8-sig")
            self.summary.setText(
                f"Выборка экспортирована: {len(self.selected_frame):,} строк. Файл: {path}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта ROI", str(exc))
