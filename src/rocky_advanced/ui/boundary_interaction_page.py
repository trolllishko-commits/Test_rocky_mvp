from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QTableView, QVBoxLayout, QWidget,
)

from rocky_advanced.ui.data_model import DataFrameTableModel


class BoundaryInteractionPage(QWidget):
    """Conservative boundary-contact summary based only on exported fields."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset: pd.DataFrame | None = None
        self.summary = pd.DataFrame()

        root = QVBoxLayout(self)
        note = QLabel(
            "Раздел анализирует только уже экспортированные записи контакта со стенками. "
            "Он не создаёт User Processes и не изменяет исходный проект Rocky."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#93c5fd;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(note)

        form = QFormLayout()
        self.boundary_col = QComboBox()
        self.force_col = QComboBox()
        self.force_col.addItem("Не использовать скалярное поле", None)
        self.force_x = QComboBox()
        self.force_y = QComboBox()
        self.force_z = QComboBox()
        for combo in (self.force_x, self.force_y, self.force_z):
            combo.addItem("Не выбрано", None)
        form.addRow("ID стенки / границы", self.boundary_col)
        form.addRow("Скалярная сила", self.force_col)
        form.addRow("Компонента силы X", self.force_x)
        form.addRow("Компонента силы Y", self.force_y)
        form.addRow("Компонента силы Z", self.force_z)
        root.addLayout(form)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Сводка по границам")
        self.calculate_button.clicked.connect(self.calculate)
        self.calculate_button.setEnabled(False)
        self.boundary_col.currentIndexChanged.connect(self._update_action_state)
        actions.addWidget(self.calculate_button)
        actions.addStretch()
        root.addLayout(actions)

        self.status = QLabel("Выберите набор контактных данных со стенками.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(self.status)

        self.capabilities = QLabel()
        self.capabilities.setWordWrap(True)
        self.capabilities.setStyleSheet("color:#94a3b8;padding:8px")
        root.addWidget(self.capabilities)

        self.table = QTableView()
        self.model = DataFrameTableModel()
        self.table.setModel(self.model)
        root.addWidget(self.table, 1)

    def _update_action_state(self, *_args) -> None:
        self.calculate_button.setEnabled(
            self.dataset is not None and self.boundary_col.currentIndex() > 0
        )

    @staticmethod
    def _choose(columns, aliases):
        lookup = {str(column).strip().lower(): str(column) for column in columns}
        for alias in aliases:
            if alias in lookup:
                return lookup[alias]
        return None

    @staticmethod
    def _set_items(combo: QComboBox, columns, first_label: str | None = None):
        combo.blockSignals(True)
        combo.clear()
        if first_label is not None:
            combo.addItem(first_label, None)
        combo.addItems([str(column) for column in columns])
        combo.blockSignals(False)

    def set_dataset(self, frame: pd.DataFrame | None) -> None:
        self.dataset = frame
        self.summary = pd.DataFrame()
        self.model.set_frame(self.summary)
        columns = [] if frame is None else [str(column) for column in frame.columns]
        numeric = [] if frame is None else [
            str(column) for column in frame.select_dtypes(include="number").columns
        ]

        self._set_items(self.boundary_col, columns, "Не выбрано")
        self._set_items(self.force_col, numeric, "Не использовать скалярное поле")
        for combo in (self.force_x, self.force_y, self.force_z):
            self._set_items(combo, numeric, "Не выбрано")

        boundary = self._choose(
            columns, ("wall_id", "boundary_id", "geometry_id", "wall_name", "boundary_name")
        )
        if boundary:
            self.boundary_col.setCurrentText(boundary)
        scalar_force = self._choose(
            numeric, ("force_magnitude", "contact_force_magnitude", "normal_force", "force_normal")
        )
        if scalar_force:
            self.force_col.setCurrentText(scalar_force)

        for combo, aliases in (
            (self.force_x, ("force_x", "contact_force_x", "normal_force_x")),
            (self.force_y, ("force_y", "contact_force_y", "normal_force_y")),
            (self.force_z, ("force_z", "contact_force_z", "normal_force_z")),
        ):
            candidate = self._choose(numeric, aliases)
            if candidate:
                combo.setCurrentText(candidate)

        self._update_action_state()
        if frame is None:
            self.status.setText("Нет активного набора данных.")
            self.capabilities.setText("")
            return

        face_id = self._choose(
            columns, ("face_id", "triangle_id", "wall_element_id", "boundary_face_id", "element_id")
        )
        position_cols = [
            self._choose(columns, aliases)
            for aliases in (
                ("contact_x", "contact_point_x", "position_x"),
                ("contact_y", "contact_point_y", "position_y"),
                ("contact_z", "contact_point_z", "position_z"),
            )
        ]
        wear_cols = [name for name in columns if "wear" in name.lower()]
        vector_available = all(combo.currentIndex() > 0 for combo in (self.force_x, self.force_y, self.force_z))
        self.status.setText(
            f"Набор: {len(frame):,} записей, {len(columns)} полей. "
            + (
                f"Найден потенциальный идентификатор границы: {boundary}."
                if boundary else
                "Явное поле ID стенки/границы не найдено; выберите его вручную, если оно присутствует."
            )
        )
        self.capabilities.setText(
            "Доступность расширенного анализа:\n"
            f"• Сводка количества контактов: {'доступна после выбора ID границы' if boundary else 'нужен wall_id / boundary_id'}.\n"
            f"• Вектор силы: {'найдены три компоненты' if vector_available else 'нужны Fx, Fy и Fz'}.\n"
            f"• Тепловая карта по поверхности: {'есть ID грани, но ещё нужна проверенная привязка к сетке' if face_id else 'нужен face/triangle ID и привязка к геометрии'}; координаты контакта: {'найдены' if all(position_cols) else 'неполные/отсутствуют'}.\n"
            f"• Износ: {'найдены поля: ' + ', '.join(wear_cols[:5]) if wear_cols else 'поле износа не экспортировано'}.\n"
            "• Импульс и интегральные моменты не вычисляются по одному snapshot: нужны временные ряды векторов силы и точки их приложения."
        )

    def calculate(self) -> None:
        if self.dataset is None or self.dataset.empty:
            QMessageBox.information(self, "Нет данных", "Загрузите контактный набор.")
            return
        if self.boundary_col.currentIndex() <= 0:
            QMessageBox.warning(self, "Нет ID границы", "Выберите поле стенки или границы.")
            return
        boundary = self.boundary_col.currentText()
        data = pd.DataFrame({"boundary": self.dataset[boundary]})
        selected_vectors = [combo.currentText() for combo in (self.force_x, self.force_y, self.force_z)]
        vector_available = all(combo.currentIndex() > 0 for combo in (self.force_x, self.force_y, self.force_z))
        force_name = None
        if vector_available:
            components = np.column_stack([
                pd.to_numeric(self.dataset[name], errors="coerce").to_numpy(dtype=float)
                for name in selected_vectors
            ])
            data["force_magnitude"] = np.linalg.norm(components, axis=1)
            force_name = "force_magnitude"
        elif self.force_col.currentData() is not None:
            force_name = self.force_col.currentText()
            data["force_magnitude"] = np.abs(
                pd.to_numeric(self.dataset[force_name], errors="coerce").to_numpy(dtype=float)
            )

        data = data.dropna(subset=["boundary"])
        if force_name:
            data["force_magnitude"] = data["force_magnitude"].replace([np.inf, -np.inf], np.nan)
            grouped = data.groupby("boundary", dropna=True).agg(
                contact_count=("boundary", "size"),
                force_samples=("force_magnitude", "count"),
                mean_force=("force_magnitude", "mean"),
                max_force=("force_magnitude", "max"),
            )
        else:
            grouped = data.groupby("boundary", dropna=True).size().to_frame("contact_count")
        grouped = grouped.reset_index().rename(columns={"boundary": "ID границы"})
        self.summary = grouped
        self.model.set_frame(grouped)
        self.status.setText(
            f"Сформирована сводка для {len(grouped):,} границ по {len(data):,} записям. "
            "Силы показаны в исходных единицах; единицы автоматически не преобразуются."
        )


