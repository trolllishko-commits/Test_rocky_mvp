from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)
from rocky_advanced.core.analysis import time_column


class PlotPage(QWidget):
    """Generic XY plot for any numeric dataset fields."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None

        root = QVBoxLayout(self)
        form = QFormLayout()
        self.x_col = QComboBox()
        self.y_col = QComboBox()
        form.addRow("Ось X", self.x_col)
        form.addRow("Ось Y", self.y_col)
        root.addLayout(form)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#111827")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.addLegend()
        root.addWidget(self.plot, 1)

        self.info = QLabel("Выберите поля для построения графика.")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(self.info)
        self.x_col.currentTextChanged.connect(self.refresh)
        self.y_col.currentTextChanged.connect(self.refresh)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.frame = frame
        previous_x, previous_y = self.x_col.currentText(), self.y_col.currentText()
        numeric = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]
        for combo in (self.x_col, self.y_col):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(numeric)
            combo.blockSignals(False)
        t_col = None if frame is None else time_column(frame)
        self.x_col.setCurrentText(previous_x if previous_x in numeric else (t_col or (numeric[0] if numeric else "")))
        next_y = next((name for name in numeric if name != self.x_col.currentText()), "")
        self.y_col.setCurrentText(previous_y if previous_y in numeric and previous_y != self.x_col.currentText() else next_y)
        self.refresh()

    def refresh(self, *_args) -> None:
        self.plot.clear()
        if self.frame is None:
            self.info.setText("Нет активного набора.")
            return
        x_name, y_name = self.x_col.currentText(), self.y_col.currentText()
        if not x_name or not y_name or x_name == y_name:
            self.info.setText("Выберите два разных числовых поля.")
            return
        x = pd.to_numeric(self.frame[x_name], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(self.frame[y_name], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        if not len(x):
            self.info.setText("Нет конечных пар значений для построения.")
            return
        curve = self.plot.plot(x, y, pen=pg.mkPen("#60a5fa", width=2), name=y_name)
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)
        self.plot.setLabel("bottom", x_name)
        self.plot.setLabel("left", y_name)
        self.info.setText(
            f"Построено точек: {len(x):,}. Отброшено строк с неполными или нечисловыми значениями: "
            f"{len(self.frame) - len(x):,}."
        )
