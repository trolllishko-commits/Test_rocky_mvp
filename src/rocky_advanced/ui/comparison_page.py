from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)
from rocky_advanced.core.analysis import compare_series, time_column


class ComparisonPage(QWidget):
    """Compare one numeric time series from two independently loaded datasets."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.datasets: dict[str, pd.DataFrame] = {}
        self.comparison: pd.DataFrame | None = None
        self.metrics: pd.DataFrame | None = None

        root = QVBoxLayout(self)
        hint = QLabel(
            "Сопоставление двух наборов по ближайшим моментам времени. "
            "Проверьте единицы времени и показателя в обоих наборах: автоматическое "
            "преобразование разных единиц пока не выполняется."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#93c5fd;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(hint)

        form = QFormLayout()
        self.left = QComboBox()
        self.right = QComboBox()
        self.field = QComboBox()
        self.left.currentTextChanged.connect(lambda _name: self._refresh_fields(self.field.currentText()))
        self.right.currentTextChanged.connect(lambda _name: self._refresh_fields(self.field.currentText()))
        form.addRow("Опорный расчёт", self.left)
        form.addRow("Сравниваемый расчёт", self.right)
        form.addRow("Сравниваемый параметр", self.field)
        root.addLayout(form)

        actions = QHBoxLayout()
        self.compare_button = QPushButton("Сравнить")
        self.compare_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Экспорт…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        actions.addWidget(self.compare_button)
        actions.addWidget(self.export_button)
        root.addLayout(actions)

        self.status = QLabel("Импортируйте два набора данных для сравнения.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-size:11pt;padding:10px;background:#19283c;border-radius:6px")
        root.addWidget(self.status)

        self.reference_plot = pg.PlotWidget()
        self.reference_plot.setBackground("#172438")
        self.reference_plot.showGrid(x=True, y=True, alpha=0.25)
        self.reference_plot.setTitle("Сравнение временных рядов")
        self.reference_plot.addLegend()
        root.addWidget(self.reference_plot, 1)
        self.difference_plot = pg.PlotWidget()
        self.difference_plot.setBackground("#172438")
        self.difference_plot.showGrid(x=True, y=True, alpha=0.25)
        self.difference_plot.setTitle("Разность: сравниваемый − опорный")
        root.addWidget(self.difference_plot, 1)
        self.table = QTableWidget()
        root.addWidget(self.table)

    def set_datasets(self, datasets: dict[str, pd.DataFrame]) -> None:
        previous_left, previous_right, previous_field = (
            self.left.currentText(), self.right.currentText(), self.field.currentText()
        )
        self.datasets = dict(datasets)
        names = list(self.datasets)
        for combo in (self.left, self.right):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if combo is self.left and previous_left in names:
                combo.setCurrentText(previous_left)
            elif combo is self.right and previous_right in names:
                combo.setCurrentText(previous_right)
            combo.blockSignals(False)
        if len(names) > 1 and self.right.currentText() == self.left.currentText():
            self.right.setCurrentIndex(1)
        self._refresh_fields(previous_field)
        self.comparison = None
        self.metrics = None
        self.export_button.setEnabled(False)
        self.status.setText(
            f"Доступно наборов: {len(names)}. Для сравнения импортируйте второй расчёт."
            if len(names) < 2 else "Выберите расчёты и показатель."
        )

    def _refresh_fields(self, previous_field: str = "") -> None:
        self.field.clear()
        left = self.datasets.get(self.left.currentText())
        right = self.datasets.get(self.right.currentText())
        if left is None or right is None:
            return
        left_numeric = set(left.select_dtypes(include="number").columns)
        right_numeric = set(right.select_dtypes(include="number").columns)
        left_time = time_column(left)
        right_time = time_column(right)
        common = [
            str(c) for c in left.columns
            if c in left_numeric.intersection(right_numeric)
            and c != left_time and c != right_time
        ]
        self.field.addItems(common)
        if previous_field in common:
            self.field.setCurrentText(previous_field)
        elif common:
            self.field.setCurrentIndex(0)

    def calculate(self) -> None:
        left = self.datasets.get(self.left.currentText())
        right = self.datasets.get(self.right.currentText())
        if left is None or right is None:
            QMessageBox.information(self, "Нет данных", "Импортируйте два набора.")
            return
        if self.left.currentText() == self.right.currentText():
            QMessageBox.warning(self, "Выбраны одинаковые наборы", "Выберите два разных набора данных.")
            return
        field = self.field.currentText()
        if not field:
            QMessageBox.warning(self, "Нет общего параметра", "В наборах нет общих числовых столбцов.")
            return
        try:
            self.comparison = compare_series(left, right, field)
            if self.comparison.empty:
                raise ValueError("Нет сопоставимых значений на общей временной шкале.")
            ref = pd.to_numeric(self.comparison["reference"], errors="coerce").to_numpy(dtype=float)
            comp = pd.to_numeric(self.comparison["comparison"], errors="coerce").to_numpy(dtype=float)
            diff = comp - ref
            finite = np.isfinite(ref) & np.isfinite(comp)
            ref, comp, diff = ref[finite], comp[finite], diff[finite]
            if not len(diff):
                raise ValueError("Нет конечных пар значений для расчёта метрик.")
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            max_abs = float(np.max(np.abs(diff)))
            bias = float(np.mean(diff))
            mape_mask = np.abs(ref) > np.finfo(float).eps
            mape = float(np.mean(np.abs(diff[mape_mask] / ref[mape_mask])) * 100.0) if mape_mask.any() else float("nan")
            self.metrics = pd.DataFrame([
                {"metric": "Сопоставленных точек", "value": int(len(diff)), "unit": "шт."},
                {"metric": "MAE", "value": mae, "unit": "единицы показателя"},
                {"metric": "RMSE", "value": rmse, "unit": "единицы показателя"},
                {"metric": "Максимальная абсолютная разность", "value": max_abs, "unit": "единицы показателя"},
                {"metric": "Среднее смещение (bias)", "value": bias, "unit": "единицы показателя"},
                {"metric": "MAPE", "value": mape, "unit": "%"},
            ])
            x = self.comparison.loc[finite, "x"].to_numpy(dtype=float)
            self.reference_plot.clear()
            self.reference_plot.addLegend()
            self.reference_plot.plot(x, ref, pen=pg.mkPen("#60a5fa", width=2), name=self.left.currentText())
            self.reference_plot.plot(x, comp, pen=pg.mkPen("#34d399", width=2), name=self.right.currentText())
            self.reference_plot.setLabel("bottom", "Время / координата сопоставления")
            self.reference_plot.setLabel("left", field)
            self.difference_plot.clear()
            self.difference_plot.plot(x, diff, pen=pg.mkPen("#fbbf24", width=2))
            self.difference_plot.setLabel("bottom", "Время / координата сопоставления")
            self.difference_plot.setLabel("left", "Разность")
            self.table.setRowCount(len(self.metrics))
            self.table.setColumnCount(len(self.metrics.columns))
            self.table.setHorizontalHeaderLabels([str(c) for c in self.metrics.columns])
            for i, row in enumerate(self.metrics.itertuples(index=False, name=None)):
                for j, value in enumerate(row):
                    self.table.setItem(i, j, QTableWidgetItem(str(value)))
            self.table.resizeColumnsToContents()
            self.export_button.setEnabled(True)
            self.status.setText(
                f"Параметр: {field}. Сопоставление по ближайшим значениям времени; "
                f"MAE = {mae:.5g}, RMSE = {rmse:.5g}, bias = {bias:.5g}."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сравнения", str(exc))

    def export_results(self) -> None:
        if self.comparison is None or self.metrics is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт сравнения", "run_comparison.xlsx", "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                self.comparison.to_excel(writer, sheet_name="Aligned series", index=False)
                self.metrics.to_excel(writer, sheet_name="Metrics", index=False)
            QMessageBox.information(self, "Экспорт", f"Результаты сохранены:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
