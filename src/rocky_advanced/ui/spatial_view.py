from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

try:
    import pyqtgraph.opengl as gl
    OPENGL_AVAILABLE = True
    OPENGL_ERROR = ""
except Exception as exc:  # OpenGL runtime support varies by graphics driver.
    gl = None
    OPENGL_AVAILABLE = False
    OPENGL_ERROR = str(exc)


def _find_coordinate(columns, axis: str) -> str | None:
    candidates = {
        axis.lower(),
        f"coordinate : {axis.lower()}",
        f"coordinate:{axis.lower()}",
        f"coordinate_{axis.lower()}",
        f"{axis.lower()}_m",
        f"position_{axis.lower()}",
        f"position : {axis.lower()}",
    }
    for column in columns:
        if str(column).strip().lower() in candidates:
            return str(column)
    return None


class SpatialView(QWidget):
    """Interactive 3D point-cloud viewport for particle snapshots."""

    MAX_RENDER_POINTS = 200_000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None
        self.scatter = None

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.x_col = QComboBox()
        self.y_col = QComboBox()
        self.z_col = QComboBox()
        self.color_col = QComboBox()
        self.color_col.addItem("Однотонная окраска", None)
        self.point_size = QDoubleSpinBox()
        self.point_size.setRange(1.0, 20.0)
        self.point_size.setValue(4.0)
        self.max_points = QSpinBox()
        self.max_points.setRange(1000, self.MAX_RENDER_POINTS)
        self.max_points.setSingleStep(10000)
        self.max_points.setValue(50000)
        for label, widget in (
            ("X", self.x_col), ("Y", self.y_col), ("Z", self.z_col),
            ("Окрас", self.color_col), ("Размер", self.point_size),
            ("Лимит точек", self.max_points),
        ):
            controls.addWidget(QLabel(label))
            controls.addWidget(widget)
        self.refresh_button = QPushButton("Обновить")
        self.refresh_button.clicked.connect(self.refresh)
        controls.addWidget(self.refresh_button)
        root.addLayout(controls)

        if OPENGL_AVAILABLE:
            self.view = gl.GLViewWidget()
            self.view.setBackgroundColor((17, 24, 39))
            self.view.opts["distance"] = 10
            self.grid = gl.GLGridItem()
            self.grid.setSize(x=10, y=10)
            self.grid.setSpacing(x=1, y=1)
            self.view.addItem(self.grid)
            self.axis = gl.GLAxisItem()
            self.axis.setSize(x=5, y=5, z=5)
            self.view.addItem(self.axis)
            root.addWidget(self.view, 1)
            self.notice = QLabel("3D-просмотр: точки окрашиваются по выбранному свойству.")
        else:
            self.view = pg.PlotWidget()
            self.view.setBackground("#111827")
            self.view.showGrid(x=True, y=True, alpha=0.25)
            root.addWidget(self.view, 1)
            self.notice = QLabel(
                "3D-движок OpenGL недоступен. Установите PyOpenGL и проверьте "
                f"графический драйвер. Подробности: {OPENGL_ERROR}"
            )
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(self.notice)

        for combo in (self.x_col, self.y_col, self.z_col, self.color_col):
            combo.currentTextChanged.connect(self._selection_changed)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.frame = frame
        columns = [] if frame is None else [str(c) for c in frame.columns]
        for combo in (self.x_col, self.y_col, self.z_col):
            previous = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(columns)
            combo.blockSignals(False)
            if previous in columns:
                combo.setCurrentText(previous)

        for combo, axis in ((self.x_col, "x"), (self.y_col, "y"), (self.z_col, "z")):
            name = _find_coordinate(columns, axis)
            if name:
                combo.setCurrentText(name)

        previous_color = self.color_col.currentText()
        self.color_col.blockSignals(True)
        self.color_col.clear()
        self.color_col.addItem("Однотонная окраска", None)
        if frame is not None:
            numeric = [str(c) for c in frame.select_dtypes(include="number").columns]
            self.color_col.addItems(numeric)
        if previous_color:
            index = self.color_col.findText(previous_color)
            if index >= 0:
                self.color_col.setCurrentIndex(index)
        self.color_col.blockSignals(False)
        self.refresh()

    def _selection_changed(self, *_args) -> None:
        self.refresh()

    def refresh(self) -> None:
        if self.frame is None or self.frame.empty:
            if OPENGL_AVAILABLE:
                if self.scatter is not None:
                    self.view.removeItem(self.scatter)
                    self.scatter = None
            else:
                self.view.clear()
            self.notice.setText("Нет данных для пространственного отображения.")
            return

        names = [self.x_col.currentText(), self.y_col.currentText(), self.z_col.currentText()]
        if any(not name for name in names):
            if OPENGL_AVAILABLE and self.scatter is not None:
                self.view.removeItem(self.scatter)
                self.scatter = None
            elif not OPENGL_AVAILABLE:
                self.view.clear()
            self.notice.setText("Выберите три координатных столбца для пространственного отображения.")
            return

        try:
            xyz = self.frame[names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        except Exception as exc:
            self.notice.setText(f"Не удалось прочитать координаты: {exc}")
            return
        valid = np.isfinite(xyz).all(axis=1)
        source_rows = np.flatnonzero(valid)
        xyz = xyz[valid]
        if not len(xyz):
            if OPENGL_AVAILABLE and self.scatter is not None:
                self.view.removeItem(self.scatter)
                self.scatter = None
            elif not OPENGL_AVAILABLE:
                self.view.clear()
            self.notice.setText("Выбранные координаты не содержат конечных числовых значений.")
            return

        limit = min(self.max_points.value(), self.MAX_RENDER_POINTS)
        if len(xyz) > limit:
            local_indices = np.linspace(0, len(xyz) - 1, num=limit, dtype=np.int64)
            xyz = xyz[local_indices]
            source_rows = source_rows[local_indices]

        minimum = xyz.min(axis=0)
        maximum = xyz.max(axis=0)
        center = (minimum + maximum) / 2.0
        span = np.maximum(maximum - minimum, 1e-6)
        normalized = xyz - center

        color_name = self.color_col.currentData()
        colors = np.tile(np.array([[0.25, 0.65, 0.95, 0.9]]), (len(xyz), 1))
        if color_name is not None and color_name in self.frame.columns:
            values = pd.to_numeric(self.frame.iloc[source_rows][color_name], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(values)
            if finite.any() and float(np.nanmax(values[finite])) > float(np.nanmin(values[finite])):
                low, high = float(np.nanmin(values[finite])), float(np.nanmax(values[finite]))
                normalized_values = np.zeros(len(values), dtype=float)
                normalized_values[finite] = (values[finite] - low) / (high - low)
                colormap = pg.colormap.get("viridis")
                mapped = colormap.map(normalized_values, mode="float")
                mapped[~finite] = np.array([0.55, 0.58, 0.62, 0.25])
                colors = mapped
            else:
                colors[:] = np.array([0.35, 0.75, 0.55, 0.9])

        if OPENGL_AVAILABLE:
            if self.scatter is not None:
                self.view.removeItem(self.scatter)
            self.scatter = gl.GLScatterPlotItem(
                pos=normalized,
                color=colors,
                size=self.point_size.value(),
                pxMode=True,
            )
            self.view.addItem(self.scatter)
            self.view.opts["center"] = QVector3D(float(center[0]), float(center[1]), float(center[2]))
            self.view.opts["distance"] = float(max(span) * 2.5 + 0.1)
            self.grid.resetTransform()
            self.grid.setSize(x=float(span[0] * 1.2 + 0.1), y=float(span[1] * 1.2 + 0.1))
            self.grid.setSpacing(x=max(float(span[0] / 10), 1e-4), y=max(float(span[1] / 10), 1e-4))
            self.axis.setSize(x=float(span[0] * 0.5 + 0.1), y=float(span[1] * 0.5 + 0.1), z=float(span[2] * 0.5 + 0.1))
        else:
            self.view.clear()
            self.view.plot(xyz[:, 0], xyz[:, 1], pen=None, symbol="o", symbolSize=self.point_size.value())
            self.view.setLabel("bottom", names[0])
            self.view.setLabel("left", names[1])

        sampled_note = f"; показано {len(xyz):,} из {int(valid.sum()):,}" if len(xyz) < int(valid.sum()) else ""
        self.notice.setText(
            f"Столбцы: {names[0]}, {names[1]}, {names[2]}. "
            f"Диапазон X/Y/Z: {span[0]:.4g} / {span[1]:.4g} / {span[2]:.4g}{sampled_note}."
        )
