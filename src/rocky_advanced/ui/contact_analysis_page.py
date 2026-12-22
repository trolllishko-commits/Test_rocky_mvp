from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg

from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)
from rocky_advanced.core.metrics import coordination_number


def _fill_table(widget: QTableWidget, frame: pd.DataFrame) -> None:
    widget.setSortingEnabled(False)
    widget.clear()
    widget.setRowCount(len(frame))
    widget.setColumnCount(len(frame.columns))
    widget.setHorizontalHeaderLabels([str(c) for c in frame.columns])
    for i, row in enumerate(frame.itertuples(index=False, name=None)):
        for j, value in enumerate(row):
            text = "" if pd.isna(value) else (f"{value:.7g}" if isinstance(value, (float, np.floating)) else str(value))
            widget.setItem(i, j, QTableWidgetItem(text))
    widget.resizeColumnsToContents()
    widget.setSortingEnabled(True)


class ContactAnalysisPage(QWidget):
    """Analyze an exported contact snapshot without assuming field names."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset: pd.DataFrame | None = None
        self.summary: pd.DataFrame | None = None
        root = QVBoxLayout(self)

        hint = QLabel(
            "Страница выполняет статистику контактного snapshot и расчёт координационного числа. "
            "Для этого выберите ID обеих сторон контакта и доступные поля силы/перекрытия. "
            "Пространственная визуализация контактной сети и выделение Force Chains пока не реализованы: "
            "для них требуются проверенные ID пар, координаты контактов и векторные силы."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#93c5fd;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(hint)

        form = QFormLayout()
        self.id_a = QComboBox()
        self.id_b = QComboBox()
        self.normal_force = QComboBox()
        self.tangential_force = QComboBox()
        self.overlap = QComboBox()
        self.histogram_field = QComboBox()
        for combo in (self.id_a, self.id_b, self.normal_force, self.tangential_force, self.overlap):
            combo.addItem("Не выбрано")
        form.addRow("ID первой частицы", self.id_a)
        form.addRow("ID второй частицы", self.id_b)
        form.addRow("Нормальная сила", self.normal_force)
        form.addRow("Тангенциальная сила", self.tangential_force)
        form.addRow("Перекрытие", self.overlap)
        form.addRow("Поле для гистограммы", self.histogram_field)
        root.addLayout(form)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Анализировать контакты")
        self.calculate_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Экспорт сводки…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.export_button)
        root.addLayout(actions)

        self.status = QLabel("Загрузите файл из contacts/ или выберите контактный набор.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-size:11pt;padding:10px;background:#19283c;border-radius:6px")
        root.addWidget(self.status)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#172438")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setTitle("Распределение выбранного контактного параметра")
        root.addWidget(self.plot, 1)
        self.table = QTableWidget()
        root.addWidget(self.table)

    def set_dataset(self, frame: pd.DataFrame | None) -> None:
        self.dataset = frame
        self.summary = None
        self.export_button.setEnabled(False)
        text_cols = [] if frame is None else [str(c) for c in frame.columns]
        numeric_cols = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]
        for combo in (self.id_a, self.id_b, self.normal_force, self.tangential_force, self.overlap):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("Не выбрано")
            combo.addItems(text_cols)
            combo.blockSignals(False)
        self.histogram_field.clear()
        self.histogram_field.addItems(numeric_cols)

        lower = {name: name.lower() for name in text_cols}
        self._select_match(self.id_a, lower, ("particle id 1", "particle 1 id", "particle a id", "id a"))
        self._select_match(self.id_b, lower, ("particle id 2", "particle 2 id", "particle b id", "id b"))
        self._select_match(self.normal_force, lower, ("normal force", "force normal"))
        self._select_match(self.tangential_force, lower, ("tangential force", "friction force"))
        self._select_match(self.overlap, lower, ("overlap", "penetration"))
        if frame is None:
            self.status.setText("Нет активного набора данных.")
            self.plot.clear()
        else:
            self.status.setText(
                f"Набор: {len(frame):,} записей, {len(frame.columns)} полей. "
                "Проверьте назначение столбцов — их имена зависят от экспортированных свойств Rocky."
            )

    @staticmethod
    def _select_match(combo, lower_names, hints):
        for i in range(1, combo.count()):
            name = combo.itemText(i)
            low = lower_names.get(name, name.lower())
            if any(hint in low for hint in hints):
                combo.setCurrentIndex(i)
                return

    def calculate(self) -> None:
        if self.dataset is None or self.dataset.empty:
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте контактный snapshot.")
            return
        rows = [{"parameter": "Контактов", "value": int(len(self.dataset)), "unit": "шт."}]
        if self.id_a.currentIndex() > 0 and self.id_b.currentIndex() > 0:
            try:
                result = coordination_number(
                    self.dataset, self.id_a.currentText(), self.id_b.currentText()
                )
                rows.extend([
                    {"parameter": "Участвующих частиц", "value": result["participating_particles"], "unit": "шт."},
                    {"parameter": "Среднее координационное число", "value": result["mean_coordination"], "unit": "—"},
                    {"parameter": "Максимальное координационное число", "value": result["max_coordination"], "unit": "—"},
                ])
            except Exception as exc:
                rows.append({"parameter": "Координационная сеть", "value": str(exc), "unit": ""})

        for label, combo in (
            ("Нормальная сила", self.normal_force),
            ("Тангенциальная сила", self.tangential_force),
            ("Перекрытие", self.overlap),
        ):
            if combo.currentIndex() == 0:
                continue
            values = pd.to_numeric(self.dataset[combo.currentText()], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            rows.extend([
                {"parameter": label + " — среднее", "value": float(values.mean()), "unit": "единицы поля Rocky"},
                {"parameter": label + " — медиана", "value": float(np.median(values)), "unit": "единицы поля Rocky"},
                {"parameter": label + " — 95-й процентиль", "value": float(np.percentile(values, 95)), "unit": "единицы поля Rocky"},
                {"parameter": label + " — максимум", "value": float(values.max()), "unit": "единицы поля Rocky"},
            ])

        self.summary = pd.DataFrame(rows)
        _fill_table(self.table, self.summary)
        self._plot_histogram()
        self.export_button.setEnabled(True)
        self.status.setText(
            f"Проанализировано записей контакта: {len(self.dataset):,}. "
            "Единицы величин берутся из исходных полей; проверьте настройки проекта Rocky."
        )

    def _plot_histogram(self) -> None:
        self.plot.clear()
        name = self.histogram_field.currentText()
        if self.dataset is None or not name:
            return
        values = pd.to_numeric(self.dataset[name], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            return
        counts, edges = np.histogram(values, bins=min(50, max(5, int(np.sqrt(len(values))))))
        centers = (edges[:-1] + edges[1:]) / 2
        widths = np.diff(edges)
        self.plot.plot(centers, counts, stepMode="center", fillLevel=0, brush=(52, 211, 153, 60), pen=pg.mkPen("#34d399", width=2))
        self.plot.setLabel("bottom", name)
        self.plot.setLabel("left", "Количество контактов")

    def export_results(self) -> None:
        if self.summary is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт сводки контактов", "contact_summary.xlsx", "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                self.summary.to_excel(writer, sheet_name="Contact summary", index=False)
                if self.dataset is not None:
                    self.dataset.to_excel(writer, sheet_name="Raw contacts", index=False)
            QMessageBox.information(self, "Экспорт", f"Результаты сохранены:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
