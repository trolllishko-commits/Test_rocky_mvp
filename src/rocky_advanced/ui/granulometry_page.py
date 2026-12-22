from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QLabel, QPushButton, QSpinBox,
    QTableView, QVBoxLayout, QWidget,
)
from rocky_advanced.core.metrics import particle_size_distribution
from rocky_advanced.ui.data_model import DataFrameTableModel


class GranulometryPage(QWidget):
    """General weighted or number-based particle size distribution."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None
        self.result = pd.DataFrame()

        root = QVBoxLayout(self)
        form = QFormLayout()
        self.size_col = QComboBox()
        self.weight_col = QComboBox()
        self.weight_col.addItem("По числу частиц", None)
        self.bins = QSpinBox()
        self.bins.setRange(5, 200)
        self.bins.setValue(30)
        form.addRow("Диаметр / размер", self.size_col)
        form.addRow("Взвешивание", self.weight_col)
        form.addRow("Число интервалов", self.bins)
        root.addLayout(form)

        self.calculate_button = QPushButton("Рассчитать распределение")
        self.calculate_button.clicked.connect(self.calculate)
        root.addWidget(self.calculate_button)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#111827")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "Размер")
        self.plot.setLabel("left", "Доля, %")
        root.addWidget(self.plot, 1)

        self.table = QTableView()
        self.model = DataFrameTableModel()
        self.table.setModel(self.model)
        root.addWidget(self.table, 1)

        self.info = QLabel("Выберите поле размера частиц.")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(self.info)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.frame = frame
        self.result = pd.DataFrame()
        numeric = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]
        for combo in (self.size_col,):
            combo.clear()
            combo.addItems(numeric)
        self.weight_col.clear()
        self.weight_col.addItem("По числу частиц", None)
        self.weight_col.addItems(numeric)
        for i, name in enumerate(numeric):
            if any(k in name.lower() for k in ("diameter", "diam", "radius", "size")):
                self.size_col.setCurrentIndex(i)
                break
        self.model.set_frame(self.result)
        self.plot.clear()
        self.info.setText(
            "Нет активного набора." if frame is None else
            f"Доступно числовых полей: {len(numeric)}. Взвешивание по массе/объёму "
            "выбирается явно через соответствующую колонку."
        )

    def calculate(self) -> None:
        if self.frame is None or not self.size_col.currentText():
            self.info.setText("Нет выбранного поля размера.")
            return
        try:
            weight_col = self.weight_col.currentText() if self.weight_col.currentIndex() > 0 else None
            self.result = particle_size_distribution(
                self.frame[self.size_col.currentText()],
                bins=self.bins.value(),
                weights=None if weight_col is None else self.frame[weight_col],
            )
            self.model.set_frame(self.result)
            self.plot.clear()
            self.plot.plot(
                self.result["size_lower"].to_numpy(dtype=float),
                self.result["fraction_pct"].to_numpy(dtype=float),
                pen=pg.mkPen("#60a5fa", width=2),
                symbol="o",
                symbolSize=5,
            )
            self.plot.setLabel("bottom", self.size_col.currentText())
            self.plot.setLabel("left", "Доля, %")
            self.info.setText(
                f"Валидных частиц: {int(self.result['count'].sum()):,}. "
                f"Сумма относительных долей: {self.result['fraction_pct'].sum():.6g}%."
            )
        except Exception as exc:
            self.info.setText(f"Ошибка расчёта: {exc}")
