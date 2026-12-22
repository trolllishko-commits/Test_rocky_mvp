from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QVBoxLayout, QWidget,
)
from rocky_advanced.core.analysis import time_column


class PlotPage(QWidget):
    """Generic multi-curve XY plotting workspace for numeric dataset fields."""

    MAX_CURVES = 16

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.x_col = QComboBox()
        controls.addWidget(QLabel("Ось X"))
        controls.addWidget(self.x_col, 1)
        controls.addWidget(QLabel("Кривые Y"))
        root.addLayout(controls)

        self.curve_list = QListWidget()
        self.curve_list.setMaximumHeight(110)
        self.curve_list.setToolTip("Выберите до 16 числовых полей для отображения на одной диаграмме.")
        root.addWidget(self.curve_list)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#111827")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.addLegend()
        root.addWidget(self.plot, 1)

        self.info = QLabel("Выберите поле X и одно или несколько полей Y.")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(self.info)
        self.x_col.currentTextChanged.connect(self.refresh)
        self.curve_list.itemChanged.connect(self.refresh)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.frame = frame
        previous_x = self.x_col.currentText()
        previous_y = {
            self.curve_list.item(i).text()
            for i in range(self.curve_list.count())
            if self.curve_list.item(i).checkState() == Qt.Checked
        }
        numeric = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]
        self.x_col.blockSignals(True)
        self.x_col.clear()
        self.x_col.addItems(numeric)
        t_col = None if frame is None else time_column(frame)
        self.x_col.setCurrentText(
            previous_x if previous_x in numeric else
            (t_col or (numeric[0] if numeric else ""))
        )
        self.x_col.blockSignals(False)

        self.curve_list.blockSignals(True)
        self.curve_list.clear()
        selected_count = 0
        for name in numeric:
            if name == self.x_col.currentText():
                continue
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            checked = name in previous_y or (not previous_y and selected_count == 0)
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            if checked:
                selected_count += 1
            self.curve_list.addItem(item)
        self.curve_list.blockSignals(False)
        self.refresh()

    def refresh(self, *_args) -> None:
        self.plot.clear()
        self.plot.addLegend()
        if self.frame is None:
            self.info.setText("Нет активного набора.")
            return
        x_name = self.x_col.currentText()
        selected = [
            self.curve_list.item(i).text()
            for i in range(self.curve_list.count())
            if self.curve_list.item(i).checkState() == Qt.Checked
        ]
        if not x_name or not selected:
            self.info.setText("Выберите поле X и хотя бы одно поле Y.")
            return
        if len(selected) > self.MAX_CURVES:
            self.info.setText(f"Выберите не более {self.MAX_CURVES} кривых на одном графике.")
            return

        x_all = pd.to_numeric(self.frame[x_name], errors="coerce").to_numpy(dtype=float)
        plotted = 0
        missing_total = 0
        for index, name in enumerate(selected):
            y_all = pd.to_numeric(self.frame[name], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(x_all) & np.isfinite(y_all)
            x, y = x_all[valid], y_all[valid]
            missing_total = max(missing_total, len(self.frame) - len(x))
            if not len(x):
                continue
            color = pg.intColor(index, hues=max(8, len(selected)))
            curve = self.plot.plot(x, y, pen=pg.mkPen(color, width=2), name=name)
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
            plotted += 1
        self.plot.setLabel("bottom", x_name)
        self.plot.setLabel("left", "Значения выбранных полей")
        self.info.setText(
            f"Кривых: {plotted}. По каждой кривой удалено строк с неполными значениями: "
            f"до {missing_total:,}. Для разных физических размерностей рекомендуется строить отдельные графики."
        )
