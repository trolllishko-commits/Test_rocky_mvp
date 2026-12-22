from __future__ import annotations

from pathlib import Path
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rocky_advanced.core.export_presets import ExportPreset
from rocky_advanced.core.analysis import time_column


class ExportDialog(QDialog):
    """Choose fields and time range, then save/reuse as an export preset."""

    def __init__(self, frame: pd.DataFrame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Экспорт данных")
        self.resize(620, 680)
        self.frame = frame

        root = QVBoxLayout(self)
        root.addWidget(QLabel("Название шаблона"))
        self.name_edit = QLineEdit("Default export")
        root.addWidget(self.name_edit)

        root.addWidget(QLabel("Поля для экспорта (снимите отметку, чтобы исключить поле)"))
        self.columns_list = QListWidget()
        for column in frame.columns:
            item = QListWidgetItem(str(column))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.columns_list.addItem(item)
        root.addWidget(self.columns_list, 1)

        root.addWidget(QLabel("Фильтр по времени (границы задаются в единицах исходного поля)"))
        time_row = QHBoxLayout()
        self.time_column = QComboBox()
        self.time_column.addItem("Не фильтровать по времени", None)
        numeric_fields = [
            str(column) for column in frame.select_dtypes(include="number").columns
        ]
        time_candidates = [
            column for column in numeric_fields
            if column.strip().lower() in {"time", "time_s", "time (s)", "simulation time", "t"}
            or "time" in column.strip().lower()
        ]
        for column in time_candidates:
            self.time_column.addItem(column, column)
        detected_time = time_column(frame)
        if detected_time:
            self.time_column.setCurrentText(detected_time)
        time_row.addWidget(self.time_column, 2)

        self.use_start = QCheckBox("От")
        self.start_value = QDoubleSpinBox()
        self.start_value.setDecimals(9)
        self.start_value.setRange(-1e15, 1e15)
        self.start_value.setEnabled(False)
        time_row.addWidget(self.use_start)
        time_row.addWidget(self.start_value, 1)

        self.use_end = QCheckBox("До")
        self.end_value = QDoubleSpinBox()
        self.end_value.setDecimals(9)
        self.end_value.setRange(-1e15, 1e15)
        self.end_value.setEnabled(False)
        time_row.addWidget(self.use_end)
        time_row.addWidget(self.end_value, 1)
        root.addLayout(time_row)

        self.time_column.currentIndexChanged.connect(self._time_field_changed)
        self._time_field_changed(self.time_column.currentIndex())
        self.use_start.toggled.connect(self.start_value.setEnabled)
        self.use_end.toggled.connect(self.end_value.setEnabled)

        self.summary = QLabel(
            "Все поля включены. Временная фильтрация применяется до выбора столбцов."
        )
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(self.summary)

        preset_row = QHBoxLayout()
        save_preset = QPushButton("Сохранить шаблон…")
        save_preset.clicked.connect(self.save_preset)
        load_preset = QPushButton("Загрузить шаблон…")
        load_preset.clicked.connect(self.load_preset)
        preset_row.addWidget(save_preset)
        preset_row.addWidget(load_preset)
        preset_row.addStretch()
        root.addLayout(preset_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.columns_list.itemChanged.connect(self._update_summary)
        self.use_start.toggled.connect(self._update_summary)
        self.use_end.toggled.connect(self._update_summary)
        self.time_column.currentIndexChanged.connect(self._update_summary)

    def _time_field_changed(self, _index: int) -> None:
        column = self.time_column.currentData()
        self.use_start.setEnabled(column is not None)
        self.use_end.setEnabled(column is not None)
        if column is None:
            self.use_start.setChecked(False)
            self.use_end.setChecked(False)
            self.start_value.setEnabled(False)
            self.end_value.setEnabled(False)
            return
        values = pd.to_numeric(self.frame[column], errors="coerce").dropna()
        if len(values):
            low, high = float(values.min()), float(values.max())
            self.start_value.setRange(low, high)
            self.end_value.setRange(low, high)
            self.start_value.setValue(low)
            self.end_value.setValue(high)

    def _make_preset(self) -> ExportPreset:
        selected = [
            self.columns_list.item(index).text()
            for index in range(self.columns_list.count())
            if self.columns_list.item(index).checkState() == Qt.Checked
        ]
        all_count = self.columns_list.count()
        if not selected:
            raise ValueError("Выберите хотя бы одно поле для экспорта")
        columns = [] if len(selected) == all_count else selected
        time_col = self.time_column.currentData()
        preset = ExportPreset(
            name=self.name_edit.text().strip() or "Export preset",
            columns=columns,
            time_column=time_col,
            time_start=self.start_value.value() if time_col is not None and self.use_start.isChecked() else None,
            time_end=self.end_value.value() if time_col is not None and self.use_end.isChecked() else None,
        )
        preset.validate()
        # Validate that the selected fields/time filter work on this dataset.
        preset.apply(self.frame.head(1))
        return preset

    def preset(self) -> ExportPreset:
        return self._make_preset()

    def save_preset(self) -> None:
        try:
            preset = self._make_preset()
            path, _ = QFileDialog.getSaveFileName(
                self, "Сохранить шаблон экспорта", "export_preset.json", "JSON (*.json)"
            )
            if not path:
                return
            preset.save(path)
            self.summary.setText(f"Шаблон сохранён: {path}")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка шаблона", str(exc))

    def load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить шаблон экспорта", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            preset = ExportPreset.load(path)
            # Validate against the current dataset before changing the controls.
            preset.apply(self.frame.head(1))
            self.name_edit.setText(preset.name)
            selected = set(preset.columns)
            for index in range(self.columns_list.count()):
                item = self.columns_list.item(index)
                item.setCheckState(
                    Qt.Checked if not selected or item.text() in selected else Qt.Unchecked
                )
            if preset.time_column is None:
                self.time_column.setCurrentIndex(0)
            else:
                index = self.time_column.findData(preset.time_column)
                if index < 0:
                    raise KeyError(f"В текущем наборе отсутствует поле времени: {preset.time_column}")
                self.time_column.setCurrentIndex(index)
            self.use_start.setChecked(preset.time_start is not None)
            self.use_end.setChecked(preset.time_end is not None)
            if preset.time_start is not None:
                self.start_value.setValue(preset.time_start)
            if preset.time_end is not None:
                self.end_value.setValue(preset.time_end)
            self._update_summary()
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка загрузки шаблона", str(exc))

    def _update_summary(self, *_args) -> None:
        selected = sum(
            self.columns_list.item(index).checkState() == Qt.Checked
            for index in range(self.columns_list.count())
        )
        total = self.columns_list.count()
        selected_count = total if selected == total else selected
        time_col = self.time_column.currentData()
        if time_col is None:
            time_text = "весь временной диапазон"
        else:
            start = self.start_value.value() if self.use_start.isChecked() else "−∞"
            end = self.end_value.value() if self.use_end.isChecked() else "+∞"
            time_text = f"{time_col}: {start} … {end}"
        self.summary.setText(f"Полей: {selected_count} из {total}. Время: {time_text}.")
