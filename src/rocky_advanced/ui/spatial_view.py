from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

try:
    import pyqtgraph.opengl as gl
    OPENGL_AVAILABLE = True
    OPENGL_ERROR = ""
except Exception as exc:  # OpenGL availability depends on the runtime graphics stack.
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
    """Interactive point-cloud viewport with field coloring and point sizing."""

    MAX_RENDER_POINTS = 200_000
    MAX_CATEGORIES = 24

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
        self.size_col = QComboBox()
        self.color_col.addItem("Однотонная окраска", None)
        self.size_col.addItem("Одинаковый размер", None)
        self.point_size = QDoubleSpinBox()
        self.point_size.setRange(1.0, 20.0)
        self.point_size.setValue(4.0)
        self.max_points = QSpinBox()
        self.max_points.setRange(1000, self.MAX_RENDER_POINTS)
        self.max_points.setSingleStep(10000)
        self.max_points.setValue(50000)
        for label, widget in (
            ("X", self.x_col),
            ("Y", self.y_col),
            ("Z", self.z_col),
            ("Окрас по", self.color_col),
            ("Размер по", self.size_col),
            ("Масштаб точек", self.point_size),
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
            self.notice = QLabel("3D-просмотр точечных объектов и частиц.")
        else:
            self.view = pg.PlotWidget()
            self.view.setBackground("#111827")
            self.view.showGrid(x=True, y=True, alpha=0.25)
            root.addWidget(self.view, 1)
            self.notice = QLabel(
                "3D-движок OpenGL недоступен. Проверьте установку PyOpenGL и "
                f"графический драйвер. Подробности: {OPENGL_ERROR}"
            )
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(self.notice)

        for combo in (self.x_col, self.y_col, self.z_col, self.color_col, self.size_col):
            combo.currentTextChanged.connect(self._selection_changed)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.frame = frame
        columns = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]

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
            color_fields = []
            for column in frame.columns:
                values = frame[column]
                # Include continuous fields and low-cardinality categories.
                if pd.api.types.is_numeric_dtype(values) or values.nunique(dropna=True) <= self.MAX_CATEGORIES:
                    color_fields.append(str(column))
            self.color_col.addItems(color_fields)
        index = self.color_col.findText(previous_color)
        if index >= 0:
            self.color_col.setCurrentIndex(index)
        self.color_col.blockSignals(False)

        previous_size = self.size_col.currentText()
        self.size_col.blockSignals(True)
        self.size_col.clear()
        self.size_col.addItem("Одинаковый размер", None)
        if frame is not None:
            self.size_col.addItems([
                str(c) for c in frame.select_dtypes(include="number").columns
            ])
        index = self.size_col.findText(previous_size)
        if index >= 0:
            self.size_col.setCurrentIndex(index)
        else:
            for i in range(self.size_col.count()):
                if any(term in self.size_col.itemText(i).lower() for term in ("diameter", "diam", "radius", "size")):
                    self.size_col.setCurrentIndex(i)
                    break
        self.size_col.blockSignals(False)
        self.refresh()

    def _selection_changed(self, *_args) -> None:
        self.refresh()

    def _clear_view(self) -> None:
        if OPENGL_AVAILABLE:
            if self.scatter is not None:
                self.view.removeItem(self.scatter)
                self.scatter = None
        else:
            self.view.clear()

    def _map_colors(self, rows: np.ndarray) -> tuple[np.ndarray, str]:
        count = len(rows)
        colors = np.tile(np.array([[0.25, 0.65, 0.95, 0.9]], dtype=float), (count, 1))
        field = self.color_col.currentText() if self.color_col.currentIndex() > 0 else None
        if field is None or self.frame is None:
            return colors, "однотонная окраска"

        values = self.frame.iloc[rows][field]
        numeric = pd.to_numeric(values, errors="coerce")
        numeric_ratio = float(numeric.notna().mean()) if len(numeric) else 0.0
        if pd.api.types.is_numeric_dtype(values) or numeric_ratio > 0.95:
            data = numeric.to_numpy(dtype=float)
            finite = np.isfinite(data)
            if not finite.any():
                return colors, f"{field}: нет числовых значений"
            low, high = np.nanpercentile(data[finite], [2, 98])
            if high > low:
                scaled = np.zeros(count, dtype=float)
                scaled[finite] = np.clip((data[finite] - low) / (high - low), 0.0, 1.0)
                colors = pg.colormap.get("viridis").map(scaled, mode="float")
                colors[~finite] = np.array([0.55, 0.58, 0.62, 0.25])
            else:
                colors[:] = np.array([0.35, 0.75, 0.55, 0.9])
            return colors, f"{field}: {low:.4g} … {high:.4g}"

        codes, categories = pd.factorize(values.astype("string").fillna("<missing>"), sort=True)
        if len(categories) > self.MAX_CATEGORIES:
            return colors, f"{field}: слишком много категорий ({len(categories)})"
        for code in range(len(categories)):
            rgb = pg.intColor(code, hues=max(1, len(categories))).getRgbF()
            colors[codes == code] = np.asarray(rgb, dtype=float)
        return colors, f"{field}: {len(categories)} категорий"

    def _map_sizes(self, rows: np.ndarray) -> tuple[float | np.ndarray, str]:
        field = self.size_col.currentText() if self.size_col.currentIndex() > 0 else None
        if field is None or self.frame is None:
            return self.point_size.value(), "одинаковый размер"
        values = pd.to_numeric(self.frame.iloc[rows][field], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            return self.point_size.value(), f"{field}: нет числовых значений"
        low, high = np.nanpercentile(values[finite], [2, 98])
        sizes = np.full(len(values), self.point_size.value(), dtype=float)
        if high > low:
            scaled = np.zeros(len(values), dtype=float)
            scaled[finite] = np.clip((values[finite] - low) / (high - low), 0.0, 1.0)
            sizes = 2.0 + scaled * self.point_size.value() * 1.5
            sizes[~finite] = 2.0
        return sizes, f"{field}: {low:.4g} … {high:.4g}"

    def refresh(self) -> None:
        if self.frame is None or self.frame.empty:
            self._clear_view()
            self.notice.setText("Нет данных для пространственного отображения.")
            return

        names = [self.x_col.currentText(), self.y_col.currentText(), self.z_col.currentText()]
        if any(not name for name in names):
            self._clear_view()
            self.notice.setText("Выберите три координатных столбца для пространственного отображения.")
            return

        try:
            xyz = self.frame[names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        except Exception as exc:
            self._clear_view()
            self.notice.setText(f"Не удалось прочитать координаты: {exc}")
            return

        valid = np.isfinite(xyz).all(axis=1)
        source_rows = np.flatnonzero(valid)
        xyz = xyz[valid]
        if not len(xyz):
            self._clear_view()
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
        colors, color_note = self._map_colors(source_rows)
        sizes, size_note = self._map_sizes(source_rows)

        if OPENGL_AVAILABLE:
            if self.scatter is not None:
                self.view.removeItem(self.scatter)
            self.scatter = gl.GLScatterPlotItem(
                pos=normalized,
                color=colors,
                size=sizes,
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
            f"Координаты: {names[0]}, {names[1]}, {names[2]}. "
            f"Диапазон: {span[0]:.4g} / {span[1]:.4g} / {span[2]:.4g}. "
            f"Цвет: {color_note}. Размер: {size_note}{sampled_note}."
        )
