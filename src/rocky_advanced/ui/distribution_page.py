from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSpinBox, QTableView, QVBoxLayout, QWidget,
)

from rocky_advanced.core.distributions import numeric_distribution
from rocky_advanced.ui.data_model import DataFrameTableModel


class DistributionPage(QWidget):
    """Generic histogram for any numeric simulation field."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None
        self.result = pd.DataFrame()
        self.summary: dict = {}

        root = QVBoxLayout(self)
        note = QLabel(
            "Строит распределение любого числового поля — координаты, "
            "температуры, напряжения, скорости, давления или другого показателя. "
            "Можно дополнительно взвесить наблюдения по выбранному полю. "
            "Единицы и физический смысл берутся из исходных данных, а не угадываются."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(note)

        form = QFormLayout()
        self.value_col = QComboBox()
        self.weight_col = QComboBox()
        self.weight_col.addItem("Без взвешивания", None)
        self.bins = QSpinBox()
        self.bins.setRange(2, 300)
        self.bins.setValue(30)
        self.display_metric = QComboBox()
        self.display_metric.addItem("Доля наблюдений, %", "count_fraction_pct")
        self.display_metric.addItem("Взвешенная доля, %", "weighted_fraction_pct")
        form.addRow("Числовое поле", self.value_col)
        form.addRow("Веса (необязательно)", self.weight_col)
        form.addRow("Число интервалов", self.bins)
        form.addRow("Показатель графика", self.display_metric)
        root.addLayout(form)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Построить распределение")
        self.calculate_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Экспорт…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.export_button)
        root.addLayout(actions)

        self.summary_label = QLabel("Загрузите набор данных с числовыми полями.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("font-size:11pt;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(self.summary_label)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#111827")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "Значение поля")
        self.plot.setLabel("left", "Доля, %")
        root.addWidget(self.plot, 1)

        self.table = QTableView()
        self.model = DataFrameTableModel()
        self.table.setModel(self.model)
        root.addWidget(self.table, 1)

        self.display_metric.currentIndexChanged.connect(self._refresh_plot)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.frame = frame
        self.result = pd.DataFrame()
        self.summary = {}
        numeric = [] if frame is None else [
            str(column) for column in frame.select_dtypes(include="number").columns
        ]

        previous_value = self.value_col.currentText()
        self.value_col.blockSignals(True)
        self.value_col.clear()
        self.value_col.addItems(numeric)
        if previous_value in numeric:
            self.value_col.setCurrentText(previous_value)
        self.value_col.blockSignals(False)

        previous_weight = self.weight_col.currentText()
        self.weight_col.blockSignals(True)
        self.weight_col.clear()
        self.weight_col.addItem("Без взвешивания", None)
        self.weight_col.addItems(numeric)
        if previous_weight in numeric:
            self.weight_col.setCurrentText(previous_weight)
        self.weight_col.blockSignals(False)

        self.model.set_frame(self.result)
        self.plot.clear()
        self.export_button.setEnabled(False)
        self.summary_label.setText(
            "Нет активного набора." if frame is None else
            f"Доступно числовых полей: {len(numeric)}. "
            "Выберите переменную и при необходимости поле весов."
        )

    def calculate(self) -> None:
        if self.frame is None or not self.value_col.currentText():
            self.summary_label.setText("Нет выбранного числового поля.")
            return
        try:
            weight_column = (
                self.weight_col.currentText()
                if self.weight_col.currentIndex() > 0 else None
            )
            weights = None if weight_column is None else self.frame[weight_column]
            self.result, self.summary = numeric_distribution(
                self.frame[self.value_col.currentText()],
                bins=self.bins.value(),
                weights=weights,
            )
            self.model.set_frame(self.result)
            self.export_button.setEnabled(True)
            self._refresh_plot()
            s = self.summary
            self.summary_label.setText(
                f"Валидных наблюдений: {s['valid_rows']:,}; исключено: {s['excluded_rows']:,}. "
                f"Минимум: {s['minimum']:.6g}; максимум: {s['maximum']:.6g}; "
                f"среднее: {s['mean']:.6g}; СКО: {s['standard_deviation']:.6g}. "
                f"Полный вес: {s['total_weight']:.6g}."
            )
        except Exception as exc:
            self.result = pd.DataFrame()
            self.summary = {}
            self.model.set_frame(self.result)
            self.export_button.setEnabled(False)
            QMessageBox.warning(self, "Ошибка распределения", str(exc))

    def _refresh_plot(self, *_args) -> None:
        self.plot.clear()
        if self.result.empty:
            return
        metric = self.display_metric.currentData()
        if metric is None:
            metric = "count_fraction_pct"
        values = pd.to_numeric(self.result[metric], errors="coerce").to_numpy(dtype=float)
        centers = self.result["center"].to_numpy(dtype=float)
        widths = (
            self.result["upper"].to_numpy(dtype=float)
            - self.result["lower"].to_numpy(dtype=float)
        )
        valid = np.isfinite(values)
        if not valid.any():
            self.summary_label.setText(
                "Невозможно отобразить взвешенную долю: сумма весов равна нулю."
            )
            return
        bars = pg.BarGraphItem(
            x=centers[valid],
            height=values[valid],
            width=widths[valid] * 0.9,
            brush=(64, 140, 210, 170),
            pen=pg.mkPen("#60a5fa"),
        )
        self.plot.addItem(bars)
        self.plot.setLabel("bottom", self.value_col.currentText() or "Значение поля")
        self.plot.setLabel(
            "left",
            "Доля наблюдений, %" if metric == "count_fraction_pct" else "Взвешенная доля, %",
        )

    def export_results(self) -> None:
        if self.result.empty:
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Экспорт распределения",
            "numeric_distribution.xlsx",
            "Excel (*.xlsx);;CSV (*.csv)",
        )
        if not path:
            return
        if not Path(path).suffix:
            path += ".csv" if "CSV" in selected_filter else ".xlsx"
        try:
            if path.lower().endswith(".csv"):
                self.result.to_csv(path, index=False, encoding="utf-8-sig")
            else:
                with pd.ExcelWriter(path, engine="openpyxl") as writer:
                    self.result.to_excel(writer, sheet_name="Distribution", index=False)
                    pd.DataFrame([self.summary]).to_excel(writer, sheet_name="Summary", index=False)
            self.summary_label.setText(self.summary_label.text() + f" Экспортировано: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
