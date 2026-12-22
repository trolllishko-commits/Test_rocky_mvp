from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)
from rocky_advanced.core.process_metrics import particle_partition_curve


class ScreeningAnalysisPage(QWidget):
    """Particle partition curve and size-separation sharpness."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset: pd.DataFrame | None = None
        self.curve: pd.DataFrame | None = None
        self.metrics: dict | None = None

        root = QVBoxLayout(self)
        hint = QLabel(
            "Нужна таблица частиц с диаметром и меткой продукта (например, "
            "undersize/oversize). Для полидисперсной системы можно использовать "
            "массу частицы как вес. Без достоверной метки продукта d50 и кривая "
            "разделения не определяются."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#93c5fd;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(hint)

        form = QFormLayout()
        self.diameter_col = QComboBox()
        self.product_col = QComboBox()
        self.weights_col = QComboBox()
        self.weights_col.addItem("По числу частиц", None)
        self.undersize_value = QLineEdit()
        self.undersize_value.setPlaceholderText("Пусто для bool или 0/1; иначе введите метку undersize")
        self.bins = QSpinBox()
        self.bins.setRange(2, 200)
        self.bins.setValue(20)
        form.addRow("Диаметр частицы", self.diameter_col)
        form.addRow("Метка продукта", self.product_col)
        form.addRow("Значение / класс undersize", self.undersize_value)
        form.addRow("Весовая колонка", self.weights_col)
        form.addRow("Число размерных классов", self.bins)
        root.addLayout(form)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Построить кривую разделения")
        self.calculate_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Экспорт…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.export_button)
        root.addLayout(actions)

        self.metrics_label = QLabel("Загрузите набор данных с размером частиц и меткой продукта.")
        self.metrics_label.setWordWrap(True)
        self.metrics_label.setStyleSheet("font-size:11pt;padding:10px;background:#19283c;border-radius:6px")
        root.addWidget(self.metrics_label)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#172438")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "Размер частиц")
        self.plot.setLabel("left", "Вероятность попадания в undersize, %")
        self.plot.setYRange(0, 100)
        self.plot.setTitle("Кривая разделения по размеру")
        root.addWidget(self.plot, 1)
        self.table = QTableWidget()
        root.addWidget(self.table)

    def set_dataset(self, frame: pd.DataFrame | None) -> None:
        self.dataset = frame
        self.curve = None
        self.metrics = None
        self.export_button.setEnabled(False)
        names = [] if frame is None else [str(c) for c in frame.columns]
        for combo in (self.diameter_col, self.product_col):
            combo.clear()
            combo.addItems(names)
        self.weights_col.clear()
        self.weights_col.addItem("По числу частиц", None)
        if frame is not None:
            self.weights_col.addItems(names)

        for i, name in enumerate(names):
            low = name.lower()
            if any(k in low for k in ("diameter", "diam", "size")):
                self.diameter_col.setCurrentIndex(i)
                break
        for i, name in enumerate(names):
            low = name.lower()
            if any(k in low for k in ("product", "stream", "outlet", "undersize", "oversize", "class")):
                self.product_col.setCurrentIndex(i)
                break
        self.metrics_label.setText(
            "Нет активного набора данных." if frame is None else
            f"Набор: {len(frame):,} строк. Выберите диаметр и достоверную метку продукта."
        )

    def calculate(self) -> None:
        if self.dataset is None:
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте таблицу.")
            return
        try:
            label = self.undersize_value.text().strip()
            weight_col = self.weights_col.currentText() if self.weights_col.currentIndex() > 0 else None
            self.curve, self.metrics = particle_partition_curve(
                self.dataset,
                self.diameter_col.currentText(),
                self.product_col.currentText(),
                undersize_value=label if label else None,
                bins=self.bins.value(),
                weights_col=weight_col,
            )
            m = self.metrics
            self.metrics_label.setText(
                f"Частиц: {m['particles']:,}    Классов: {m['size_bins']}\n"
                f"d25 = {m['d25']:.6g}    d50 = {m['d50']:.6g}    d75 = {m['d75']:.6g}\n"
                f"Вероятная ошибка Epm = (d25−d75)/2: {m['probable_error']:.6g}    "
                f"Imperfection = Epm/d50: {m['imperfection']:.6g}"
            )
            self.plot.clear()
            self.plot.plot(
                self.curve["size_mid"].to_numpy(dtype=float),
                self.curve["undersize_probability_pct"].to_numpy(dtype=float),
                pen=pg.mkPen("#60a5fa", width=2),
                symbol="o",
                symbolSize=7,
            )
            self.plot.setYRange(0, 100)
            self.table.setRowCount(len(self.curve))
            self.table.setColumnCount(len(self.curve.columns))
            self.table.setHorizontalHeaderLabels([str(c) for c in self.curve.columns])
            for i, row in enumerate(self.curve.itertuples(index=False, name=None)):
                for j, value in enumerate(row):
                    text = "" if pd.isna(value) else (f"{value:.7g}" if isinstance(value, (float, np.floating)) else str(value))
                    self.table.setItem(i, j, QTableWidgetItem(text))
            self.table.resizeColumnsToContents()
            self.export_button.setEnabled(True)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка анализа разделения", str(exc))

    def export_results(self) -> None:
        if self.curve is None or self.metrics is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт кривой разделения", "partition_curve.xlsx", "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                self.curve.to_excel(writer, sheet_name="Partition curve", index=False)
                pd.DataFrame([self.metrics]).to_excel(writer, sheet_name="Metrics", index=False)
            QMessageBox.information(self, "Экспорт", f"Результаты сохранены:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
