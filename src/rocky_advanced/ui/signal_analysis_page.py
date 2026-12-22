from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from rocky_advanced.core.time_series import analyze_time_series
from rocky_advanced.ui.data_model import DataFrameTableModel


class SignalAnalysisPage(QWidget):
    """General time-series statistics and FFT for any selected scalar field."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame: pd.DataFrame | None = None
        self.time_series = pd.DataFrame()
        self.spectrum = pd.DataFrame()
        self.summary: dict = {}

        root = QVBoxLayout(self)
        note = QLabel(
            "Общий анализ временного сигнала: временной график, статистика, "
            "односторонний амплитудный спектр и доминирующая частота. "
            "Физический смысл и единицы полей не угадываются. Если в таблице "
            "несколько объектов с одинаковыми отметками времени, сначала выберите "
            "один объект или группу фильтром Pipeline."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#94a3b8;padding:5px")
        root.addWidget(note)

        form = QFormLayout()
        self.time_col = QComboBox()
        self.signal_col = QComboBox()
        self.time_unit = QLineEdit("исходная единица")
        self.time_unit.setPlaceholderText("Например: s, ms, iteration")
        self.signal_unit = QLineEdit()
        self.signal_unit.setPlaceholderText("Например: Pa, m/s, K (необязательно)")
        self.window = QComboBox()
        self.window.addItem("Hann", "hann")
        self.window.addItem("Hamming", "hamming")
        self.window.addItem("Прямоугольное", "rectangular")
        self.detrend = QCheckBox("Удалить среднее значение перед FFT")
        self.detrend.setChecked(True)
        self.uniform_tolerance = QDoubleSpinBox()
        self.uniform_tolerance.setRange(0.0, 25.0)
        self.uniform_tolerance.setDecimals(3)
        self.uniform_tolerance.setSingleStep(0.1)
        self.uniform_tolerance.setValue(1.0)
        self.uniform_tolerance.setSuffix(" %")
        form.addRow("Поле времени", self.time_col)
        form.addRow("Поле сигнала", self.signal_col)
        form.addRow("Единица времени (подпись)", self.time_unit)
        form.addRow("Единица сигнала (подпись)", self.signal_unit)
        form.addRow("Оконная функция", self.window)
        form.addRow("Допуск неравномерности шага", self.uniform_tolerance)
        form.addRow("", self.detrend)
        root.addLayout(form)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Анализировать сигнал")
        self.calculate_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Экспорт…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.export_button)
        root.addLayout(actions)

        self.summary_label = QLabel(
            "Загрузите временной ряд и выберите поля времени и сигнала."
        )
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            "font-size:11pt;padding:8px;background:#19283c;border-radius:6px"
        )
        root.addWidget(self.summary_label)

        splitter = QSplitter()
        self.signal_plot = pg.PlotWidget()
        self.signal_plot.setBackground("#111827")
        self.signal_plot.showGrid(x=True, y=True, alpha=0.25)
        self.signal_plot.setTitle("Сигнал во времени")
        splitter.addWidget(self.signal_plot)

        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setBackground("#111827")
        self.spectrum_plot.showGrid(x=True, y=True, alpha=0.25)
        self.spectrum_plot.setTitle("Амплитудный спектр")
        splitter.addWidget(self.spectrum_plot)
        splitter.setSizes([500, 500])
        root.addWidget(splitter, 2)

        self.table = QTableView()
        self.model = DataFrameTableModel()
        self.table.setModel(self.model)
        root.addWidget(self.table, 1)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.frame = frame
        self.time_series = pd.DataFrame()
        self.spectrum = pd.DataFrame()
        self.summary = {}
        numeric = [] if frame is None else [
            str(column) for column in frame.select_dtypes(include="number").columns
        ]

        previous_time = self.time_col.currentText()
        self.time_col.blockSignals(True)
        self.time_col.clear()
        self.time_col.addItems(numeric)
        lowered = {column.strip().lower(): column for column in numeric}
        preferred_time = next(
            (
                lowered[candidate]
                for candidate in (
                    "time", "time_s", "time_ms", "time (s)",
                    "simulation time", "timestamp", "t", "step", "iteration",
                )
                if candidate in lowered
            ),
            None,
        )
        if previous_time in numeric:
            self.time_col.setCurrentText(previous_time)
        elif preferred_time is not None:
            self.time_col.setCurrentText(preferred_time)
        self.time_col.blockSignals(False)

        previous_signal = self.signal_col.currentText()
        self.signal_col.blockSignals(True)
        self.signal_col.clear()
        self.signal_col.addItems(numeric)
        if previous_signal in numeric and previous_signal != self.time_col.currentText():
            self.signal_col.setCurrentText(previous_signal)
        else:
            candidate = next(
                (column for column in numeric if column != self.time_col.currentText()),
                None,
            )
            if candidate is not None:
                self.signal_col.setCurrentText(candidate)
        self.signal_col.blockSignals(False)

        self.model.set_frame(self.spectrum)
        self.signal_plot.clear()
        self.spectrum_plot.clear()
        self.export_button.setEnabled(False)
        self.summary_label.setText(
            "Нет активного набора." if frame is None else
            f"Доступно числовых полей: {len(numeric)}. "
            "Выберите одну временную зависимость."
        )

    def calculate(self) -> None:
        if self.frame is None:
            self.summary_label.setText("Нет активного набора данных.")
            return
        time_column = self.time_col.currentText()
        signal_column = self.signal_col.currentText()
        if not time_column or not signal_column or time_column == signal_column:
            QMessageBox.information(
                self,
                "Выбор полей",
                "Выберите разные числовые поля времени и сигнала.",
            )
            return

        try:
            self.time_series, self.spectrum, self.summary = analyze_time_series(
                self.frame[time_column],
                self.frame[signal_column],
                window=str(self.window.currentData()),
                detrend_mean=self.detrend.isChecked(),
                uniformity_tolerance_pct=self.uniform_tolerance.value(),
            )

            time_label = self.time_unit.text().strip() or "исходная единица"
            signal_label = self.signal_unit.text().strip()
            self.signal_plot.clear()
            self.signal_plot.plot(
                self.time_series["time"].to_numpy(dtype=float),
                self.time_series["value"].to_numpy(dtype=float),
                pen=pg.mkPen("#60a5fa", width=2),
            )
            self.signal_plot.setLabel("bottom", f"Время, {time_label}")
            self.signal_plot.setLabel(
                "left", f"Сигнал, {signal_label}" if signal_label else "Сигнал"
            )

            self.spectrum_plot.clear()
            if self.summary["spectrum_available"]:
                self.spectrum_plot.plot(
                    self.spectrum["frequency"].to_numpy(dtype=float),
                    self.spectrum["amplitude"].to_numpy(dtype=float),
                    pen=pg.mkPen("#34d399", width=2),
                )
                self.spectrum_plot.setLabel("bottom", f"Частота, 1/{time_label}")
                self.spectrum_plot.setLabel(
                    "left", f"Амплитуда, {signal_label}" if signal_label else "Амплитуда"
                )
                self.spectrum_plot.setTitle("Односторонний амплитудный спектр")
            else:
                self.spectrum_plot.setTitle(self.summary["spectrum_note"])

            self.model.set_frame(self.spectrum)
            summary = self.summary
            dominant = (
                f"Доминирующая частота: {summary['dominant_frequency']:.6g} "
                f"1/{time_label}; амплитуда: {summary['dominant_amplitude']:.6g}."
                if summary["spectrum_available"] else
                summary["spectrum_note"]
            )
            self.summary_label.setText(
                f"Отсчётов: {summary['sample_count']:,}; "
                f"исключено строк: {summary['excluded_rows']:,}. "
                f"Диапазон сигнала: {summary['minimum']:.6g} … "
                f"{summary['maximum']:.6g}; среднее: {summary['mean']:.6g}; "
                f"RMS: {summary['rms']:.6g}; СКО: "
                f"{summary['standard_deviation']:.6g}; "
                f"peak-to-peak: {summary['peak_to_peak']:.6g}.\n"
                f"Длительность: {summary['duration']:.6g} {time_label}; "
                f"медианный шаг: {summary['median_time_step']:.6g}; "
                f"неравномерность шага: "
                f"{summary['sampling_jitter_pct']:.4g}%. {dominant}"
            )
            self.export_button.setEnabled(True)
        except Exception as exc:
            self.time_series = pd.DataFrame()
            self.spectrum = pd.DataFrame()
            self.summary = {}
            self.model.set_frame(self.spectrum)
            self.export_button.setEnabled(False)
            QMessageBox.warning(self, "Ошибка анализа временного ряда", str(exc))

    def export_results(self) -> None:
        if self.time_series.empty:
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Экспорт анализа временного ряда",
            "time_series_analysis.xlsx",
            "Excel (*.xlsx);;CSV (*.csv)",
        )
        if not path:
            return
        if not Path(path).suffix:
            path += ".csv" if "CSV" in selected_filter else ".xlsx"
        try:
            if path.lower().endswith(".csv"):
                self.time_series.to_csv(path, index=False, encoding="utf-8-sig")
            else:
                with pd.ExcelWriter(path, engine="openpyxl") as writer:
                    self.time_series.to_excel(writer, sheet_name="Signal", index=False)
                    self.spectrum.to_excel(writer, sheet_name="Spectrum", index=False)
                    pd.DataFrame([self.summary]).to_excel(
                        writer, sheet_name="Summary", index=False
                    )
            self.summary_label.setText(
                self.summary_label.text() + f" Экспортировано: {path}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
