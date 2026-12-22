from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rocky_advanced.core.mesh_io import read_stl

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
    """Interactive point-cloud viewport with optional STL surface overlay."""

    MAX_RENDER_POINTS = 200_000
    MAX_CATEGORIES = 24
    MAX_RENDER_TRIANGLES = 250_000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None
        self.geometry: dict | None = None
        self.geometry_hidden = False
        self.manual_mesh_data: dict | None = None
        self.mesh_vertices: np.ndarray | None = None
        self.mesh_faces: np.ndarray | None = None
        self.mesh_path: str | None = None
        self.scatter = None
        self.mesh_item = None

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

        self.mesh_scale = QDoubleSpinBox()
        self.mesh_scale.setRange(1e-9, 1e9)
        self.mesh_scale.setDecimals(9)
        self.mesh_scale.setValue(1.0)
        self.mesh_scale.setSingleStep(0.1)
        self.mesh_scale.setToolTip(
            "Масштаб STL относительно координат частиц. "
            "Файл STL не содержит надёжной информации о физических единицах."
        )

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
            ("Масштаб STL", self.mesh_scale),
            ("Лимит точек", self.max_points),
        ):
            controls.addWidget(QLabel(label))
            controls.addWidget(widget)

        self.refresh_button = QPushButton("Обновить")
        self.refresh_button.clicked.connect(self.refresh)
        controls.addWidget(self.refresh_button)
        root.addLayout(controls)

        geometry_controls = QHBoxLayout()
        self.load_mesh_button = QPushButton("Открыть STL…")
        self.load_mesh_button.clicked.connect(self.open_mesh)
        self.mesh_name = QLabel("Геометрия не загружена")
        self.mesh_name.setMinimumWidth(140)
        self.remove_mesh_button = QPushButton("Удалить геометрию")
        self.remove_mesh_button.setEnabled(False)
        self.remove_mesh_button.clicked.connect(self.remove_mesh)
        geometry_controls.addWidget(self.load_mesh_button)
        geometry_controls.addWidget(self.mesh_name, 1)
        geometry_controls.addWidget(self.remove_mesh_button)
        root.addLayout(geometry_controls)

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
        self.mesh_scale.valueChanged.connect(self._selection_changed)
        self.point_size.valueChanged.connect(self._selection_changed)
        self.max_points.valueChanged.connect(self._selection_changed)

    # ------------------------------------------------------------------
    # Dataset and geometry state
    # ------------------------------------------------------------------
    def set_frame(
        self,
        frame: pd.DataFrame | None,
        geometry: dict | None = None,
    ) -> None:
        self.frame = frame

        # A geometry object is stable across animation time steps. Do not rebuild
        # its mesh for every frame; reset visibility only when the active source changes.
        if geometry is not self.geometry:
            self.geometry = geometry
            self.geometry_hidden = False
            if geometry is not None:
                self._set_mesh_data(geometry, label="Геометрия набора данных", refresh=False)
            elif self.manual_mesh_data is not None:
                self._set_mesh_data(
                    self.manual_mesh_data,
                    label=Path(self.manual_mesh_data["path"]).name,
                    refresh=False,
                )
            else:
                self._set_mesh_data(None, refresh=False)

        columns = [] if frame is None else [
            str(column) for column in frame.select_dtypes(include="number").columns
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
            preferred = _find_coordinate(columns, axis)
            if preferred:
                combo.setCurrentText(preferred)

        previous_color = self.color_col.currentText()
        self.color_col.blockSignals(True)
        self.color_col.clear()
        self.color_col.addItem("Однотонная окраска", None)
        if frame is not None:
            for column in frame.columns:
                values = frame[column]
                if (
                    pd.api.types.is_numeric_dtype(values)
                    or values.nunique(dropna=True) <= self.MAX_CATEGORIES
                ):
                    self.color_col.addItem(str(column))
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
                str(column) for column in frame.select_dtypes(include="number").columns
            ])
        index = self.size_col.findText(previous_size)
        if index >= 0:
            self.size_col.setCurrentIndex(index)
        else:
            for index in range(self.size_col.count()):
                if any(
                    term in self.size_col.itemText(index).lower()
                    for term in ("diameter", "diam", "radius", "size")
                ):
                    self.size_col.setCurrentIndex(index)
                    break
        self.size_col.blockSignals(False)
        self.refresh()

    def open_mesh(self) -> None:
        if not OPENGL_AVAILABLE:
            QMessageBox.information(
                self,
                "3D недоступен",
                "Для наложения STL требуется рабочий OpenGL-драйвер и PyOpenGL.",
            )
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть STL-геометрию", "", "STL mesh (*.stl)"
        )
        if not path:
            return

        try:
            vertices, faces = read_stl(path)
            self.manual_mesh_data = {
                "kind": "stl",
                "vertices": vertices,
                "faces": faces,
                "units": "unspecified",
                "path": path,
            }
            # A manually selected STL acts as an overlay over the active point cloud.
            self.geometry = None
            self.geometry_hidden = False
            self._set_mesh_data(
                self.manual_mesh_data,
                label=Path(path).name,
                refresh=True,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка чтения STL", str(exc))

    def remove_mesh(self) -> None:
        if self.geometry is not None:
            self.geometry_hidden = True
            self._clear_view(include_mesh=True)
            self.notice.setText("STL-геометрия набора скрыта.")
            return

        self.manual_mesh_data = None
        self._set_mesh_data(None, refresh=True)

    def _set_mesh_data(
        self,
        geometry: dict | None,
        *,
        label: str | None = None,
        refresh: bool = True,
    ) -> None:
        if geometry is None:
            self.mesh_vertices = None
            self.mesh_faces = None
            self.mesh_path = None
            self.mesh_name.setText("Геометрия не загружена")
            self.mesh_name.setToolTip("")
            self.remove_mesh_button.setEnabled(False)
            if refresh:
                self.refresh()
            return

        vertices = np.asarray(geometry.get("vertices"), dtype=float)
        faces = np.asarray(geometry.get("faces"), dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("STL vertices must have shape (N, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
            raise ValueError("STL faces must have shape (M, 3) and be non-empty")
        if not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError("STL vertices must be non-empty and finite")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("STL face index is outside the vertex array")

        self.mesh_vertices = vertices
        self.mesh_faces = faces
        self.mesh_path = str(geometry.get("path") or geometry.get("source_path") or "")
        display_name = label or Path(self.mesh_path).name or "Геометрия набора данных"
        self.mesh_name.setText(f"{display_name} ({len(faces):,} треугольников)")
        self.mesh_name.setToolTip(
            f"{self.mesh_path}\nЕдиницы STL не определены. Задайте масштаб вручную."
            if self.mesh_path
            else "Единицы STL не определены. Задайте масштаб вручную."
        )
        self.remove_mesh_button.setEnabled(True)
        if refresh:
            self.refresh()

    def _selection_changed(self, *_args) -> None:
        self.refresh()

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------
    def _clear_view(self, *, include_mesh: bool = True) -> None:
        if OPENGL_AVAILABLE:
            if self.scatter is not None:
                self.view.removeItem(self.scatter)
                self.scatter = None
            if include_mesh and self.mesh_item is not None:
                self.view.removeItem(self.mesh_item)
                self.mesh_item = None
        else:
            self.view.clear()

    def _draw_mesh(self, vertices: np.ndarray, faces: np.ndarray, *, color) -> None:
        if not OPENGL_AVAILABLE or not len(faces):
            return
        shown_faces = faces
        if len(faces) > self.MAX_RENDER_TRIANGLES:
            selected = np.linspace(
                0, len(faces) - 1, num=self.MAX_RENDER_TRIANGLES, dtype=np.int64
            )
            shown_faces = faces[selected]
        mesh_data = gl.MeshData(vertexes=vertices, faces=shown_faces)
        self.mesh_item = gl.GLMeshItem(
            meshdata=mesh_data,
            color=color,
            shader="shaded",
            smooth=False,
            drawEdges=False,
            drawFaces=True,
            glOptions="translucent",
        )
        self.view.addItem(self.mesh_item)

    def _set_camera_and_axes(
        self,
        center: np.ndarray,
        span: np.ndarray,
    ) -> None:
        if not OPENGL_AVAILABLE:
            return
        # All rendered objects are translated by -center, so camera target is origin.
        self.view.opts["center"] = QVector3D(0.0, 0.0, 0.0)
        self.view.opts["distance"] = float(max(span) * 2.5 + 0.1)
        self.grid.resetTransform()
        self.grid.setSize(
            x=float(span[0] * 1.2 + 0.1),
            y=float(span[1] * 1.2 + 0.1),
        )
        self.grid.setSpacing(
            x=max(float(span[0] / 10), 1e-4),
            y=max(float(span[1] / 10), 1e-4),
        )
        self.axis.setSize(
            x=float(span[0] * 0.5 + 0.1),
            y=float(span[1] * 0.5 + 0.1),
            z=float(span[2] * 0.5 + 0.1),
        )

    def _show_mesh_only(self) -> bool:
        if self.mesh_vertices is None or self.mesh_faces is None:
            return False
        vertices = self.mesh_vertices * float(self.mesh_scale.value())
        if not np.isfinite(vertices).all() or not len(vertices):
            self.notice.setText("STL содержит недопустимые координаты.")
            return False

        minimum = vertices.min(axis=0)
        maximum = vertices.max(axis=0)
        center = (minimum + maximum) / 2.0
        span = np.maximum(maximum - minimum, 1e-6)
        display_vertices = vertices - center

        self._clear_view(include_mesh=True)
        if OPENGL_AVAILABLE:
            self._draw_mesh(
                display_vertices,
                self.mesh_faces,
                color=(0.45, 0.67, 0.9, 0.85),
            )
            self._set_camera_and_axes(center, span)
        else:
            sample_count = min(len(vertices), 100_000)
            sample_indices = np.linspace(
                0, len(vertices) - 1, num=sample_count, dtype=np.int64
            )
            preview = vertices[sample_indices]
            self.view.plot(
                preview[:, 0],
                preview[:, 1],
                pen=None,
                symbol="o",
                symbolSize=2,
            )
            self.view.setLabel("bottom", "X")
            self.view.setLabel("left", "Y")

        self.notice.setText(
            f"STL-геометрия: {Path(self.mesh_path).name if self.mesh_path else 'загружена'}. "
            f"Треугольников: {len(self.mesh_faces):,}. "
            "Единицы STL не заданы; масштаб задаётся вручную."
        )
        return True

    def _refresh_mesh(self) -> None:
        if self.mesh_vertices is None or self.mesh_faces is None:
            try:
                self._set_mesh_data(
                    self.geometry,
                    label="Геометрия набора данных",
                    refresh=False,
                )
            except Exception as exc:
                self._clear_view(include_mesh=True)
                self.notice.setText(f"Не удалось загрузить STL-геометрию: {exc}")
                return

        self._show_mesh_only()

    # ------------------------------------------------------------------
    # Particle display styling
    # ------------------------------------------------------------------
    def _map_colors(self, rows: np.ndarray) -> tuple[np.ndarray, str]:
        count = len(rows)
        colors = np.tile(
            np.array([[0.25, 0.65, 0.95, 0.9]], dtype=float),
            (count, 1),
        )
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
                scaled[finite] = np.clip(
                    (data[finite] - low) / (high - low), 0.0, 1.0
                )
                colors = pg.colormap.get("viridis").map(scaled, mode="float")
                colors[~finite] = np.array([0.55, 0.58, 0.62, 0.25])
            else:
                colors[:] = np.array([0.35, 0.75, 0.55, 0.9])
            return colors, f"{field}: {low:.4g} … {high:.4g}"

        codes, categories = pd.factorize(
            values.astype("string").fillna("<missing>"),
            sort=True,
        )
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
        values = pd.to_numeric(
            self.frame.iloc[rows][field], errors="coerce"
        ).to_numpy(dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            return self.point_size.value(), f"{field}: нет числовых значений"
        low, high = np.nanpercentile(values[finite], [2, 98])
        sizes = np.full(len(values), self.point_size.value(), dtype=float)
        if high > low:
            scaled = np.zeros(len(values), dtype=float)
            scaled[finite] = np.clip(
                (values[finite] - low) / (high - low), 0.0, 1.0
            )
            sizes = 2.0 + scaled * self.point_size.value() * 1.5
            sizes[~finite] = 2.0
        return sizes, f"{field}: {low:.4g} … {high:.4g}"

    # ------------------------------------------------------------------
    # Main rendering entry point
    # ------------------------------------------------------------------
    def refresh(self) -> None:
        if self.geometry is not None:
            if self.geometry_hidden:
                self._clear_view(include_mesh=True)
                self.notice.setText("STL-геометрия набора скрыта.")
            else:
                self._refresh_mesh()
            return

        if self.frame is None or self.frame.empty:
            if self.manual_mesh_data is not None and self._show_mesh_only():
                return
            self._clear_view(include_mesh=True)
            self.notice.setText("Нет данных для пространственного отображения.")
            return

        names = [
            self.x_col.currentText(),
            self.y_col.currentText(),
            self.z_col.currentText(),
        ]
        if any(not name for name in names):
            if self.manual_mesh_data is not None and self._show_mesh_only():
                return
            self._clear_view(include_mesh=True)
            self.notice.setText(
                "Выберите три координатных столбца для пространственного отображения."
            )
            return

        try:
            xyz = self.frame[names].apply(
                pd.to_numeric, errors="coerce"
            ).to_numpy(dtype=float)
        except Exception as exc:
            self._clear_view(include_mesh=True)
            self.notice.setText(f"Не удалось прочитать координаты: {exc}")
            return

        valid = np.isfinite(xyz).all(axis=1)
        source_rows = np.flatnonzero(valid)
        xyz = xyz[valid]
        if not len(xyz):
            if self.manual_mesh_data is not None and self._show_mesh_only():
                return
            self._clear_view(include_mesh=True)
            self.notice.setText(
                "Выбранные координаты не содержат конечных числовых значений."
            )
            return

        limit = min(self.max_points.value(), self.MAX_RENDER_POINTS)
        if len(xyz) > limit:
            local_indices = np.linspace(
                0, len(xyz) - 1, num=limit, dtype=np.int64
            )
            xyz = xyz[local_indices]
            source_rows = source_rows[local_indices]

        minimum = xyz.min(axis=0)
        maximum = xyz.max(axis=0)
        if self.manual_mesh_data is not None and self.mesh_vertices is not None:
            mesh_vertices = self.mesh_vertices * float(self.mesh_scale.value())
            if np.isfinite(mesh_vertices).all() and len(mesh_vertices):
                minimum = np.minimum(minimum, mesh_vertices.min(axis=0))
                maximum = np.maximum(maximum, mesh_vertices.max(axis=0))
        center = (minimum + maximum) / 2.0
        span = np.maximum(maximum - minimum, 1e-6)
        normalized = xyz - center

        colors, color_note = self._map_colors(source_rows)
        sizes, size_note = self._map_sizes(source_rows)

        self._clear_view(include_mesh=True)
        if OPENGL_AVAILABLE:
            if (
                self.manual_mesh_data is not None
                and self.mesh_vertices is not None
                and self.mesh_faces is not None
            ):
                mesh_vertices = (
                    self.mesh_vertices * float(self.mesh_scale.value()) - center
                )
                self._draw_mesh(
                    mesh_vertices,
                    self.mesh_faces,
                    color=(0.45, 0.67, 0.9, 0.45),
                )
            self.scatter = gl.GLScatterPlotItem(
                pos=normalized,
                color=colors,
                size=sizes,
                pxMode=True,
            )
            self.view.addItem(self.scatter)
            self._set_camera_and_axes(center, span)
        else:
            self.view.plot(
                xyz[:, 0],
                xyz[:, 1],
                pen=None,
                symbol="o",
                symbolSize=self.point_size.value(),
            )
            self.view.setLabel("bottom", names[0])
            self.view.setLabel("left", names[1])

        sampled_note = (
            f"; показано {len(xyz):,} из {int(valid.sum()):,}"
            if len(xyz) < int(valid.sum())
            else ""
        )
        self.notice.setText(
            f"Координаты: {names[0]}, {names[1]}, {names[2]}. "
            f"Диапазон: {span[0]:.4g} / {span[1]:.4g} / {span[2]:.4g}. "
            f"Цвет: {color_note}. Размер: {size_note}{sampled_note}."
        )
