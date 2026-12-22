from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from rocky_advanced.core.particle_analysis import (
    derive_particle_kinematics,
    directional_transport_metrics,
    summarize_trajectories,
)


def _fill_table(widget: QTableWidget, frame: pd.DataFrame, max_rows: int = 1500) -> None:
    view = frame.head(max_rows)
    widget.setSortingEnabled(False)
    widget.clear()
    widget.setRowCount(len(view))
    widget.setColumnCount(len(view.columns))
    widget.setHorizontalHeaderLabels([str(c) for c in view.columns])
    for row_index, row in enumerate(view.itertuples(index=False, name=None)):
        for col_index, value in enumerate(row):
            if pd.isna(value):
                text = ""
            elif isinstance(value, (float, np.floating)):
                text = f"{value:.7g}"
            else:
                text = str(value)
            widget.setItem(row_index, col_index, QTableWidgetItem(text))
    widget.resizeColumnsToContents()
    widget.setSortingEnabled(True)


def _set_preferred(combo: QComboBox, preferred: tuple[str, ...]) -> None:
    choices = {combo.itemText(i).strip().lower(): i for i in range(combo.count())}
    for candidate in preferred:
        if candidate.lower() in choices:
            combo.setCurrentIndex(choices[candidate.lower()])
            return


def _make_axis_spin(value: float = 0.0) -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setRange(-1e6, 1e6)
    widget.setDecimals(6)
    widget.setValue(value)
    widget.setSingleStep(0.1)
    return widget


class ParticleAnalysisPage(QWidget):
    """GUI for ID-based particle kinematics and transport metrics."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset: pd.DataFrame | None = None
        self.derived: pd.DataFrame | None = None
        self.summary: pd.DataFrame | None = None
        self.particle_select = QComboBox()

        root = QVBoxLayout(self)
        hint = QLabel(
            "Расчёт траекторий требует устойчивого идентификатора частицы, "
            "сохранённого между временными шагами. Индекс строки или порядок "
            "частиц в snapshot не считается идентификатором."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#fbbf24;padding:8px;background:#282c35;border-radius:6px")
        root.addWidget(hint)

        form = QFormLayout()
        self.id_col = QComboBox()
        self.time_col = QComboBox()
        self.x_col = QComboBox()
        self.y_col = QComboBox()
        self.z_col = QComboBox()
        self.length_unit = QComboBox()
        self.length_unit.addItem("Выберите единицы…", None)
        self.length_unit.addItem("m", 1.0)
        self.length_unit.addItem("mm", 1e-3)
        self.length_unit.addItem("cm", 1e-2)
        self.time_unit = QComboBox()
        self.time_unit.addItem("Выберите единицы…", None)
        self.time_unit.addItem("s", 1.0)
        self.time_unit.addItem("ms", 1e-3)
        self.time_unit.addItem("min", 60.0)
        self.transport_axis = [_spin for _spin in (_make_axis_spin(1.0), _make_axis_spin(), _make_axis_spin())]
        self.lateral_axis = [_make_axis_spin(), _make_axis_spin(1.0), _make_axis_spin()]
        transport_row = QHBoxLayout()
        lateral_row = QHBoxLayout()
        for label, widget in zip("XYZ", self.transport_axis):
            transport_row.addWidget(QLabel(label))
            transport_row.addWidget(widget)
        for label, widget in zip("XYZ", self.lateral_axis):
            lateral_row.addWidget(QLabel(label))
            lateral_row.addWidget(widget)
        form.addRow("Направление транспортирования u", transport_row)
        form.addRow("Поперечное направление v", lateral_row)
        form.addRow("ID частицы", self.id_col)
        form.addRow("Время", self.time_col)
        form.addRow("Координата X", self.x_col)
        form.addRow("Координата Y", self.y_col)
        form.addRow("Координата Z", self.z_col)
        form.addRow("Единица координат", self.length_unit)
        form.addRow("Единица времени", self.time_unit)
        form.addRow("Частица для отображения траектории", self.particle_select)
        self.particle_select.currentTextChanged.connect(self._plot_selected_particle)
        root.addLayout(form)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Рассчитать кинематику")
        self.calculate_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Экспорт результатов…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.export_button)
        actions.addStretch()
        root.addLayout(actions)

        self.metrics_label = QLabel("Загрузите набор данных с координатами частиц.")
        self.metrics_label.setWordWrap(True)
        self.metrics_label.setStyleSheet("font-size:12pt;padding:10px;background:#19283c;border-radius:6px")
        root.addWidget(self.metrics_label)

        splitter = QSplitter(Qt.Vertical)
        self.path_plot = pg.PlotWidget()
        self.path_plot.setBackground("#172438")
        self.path_plot.showGrid(x=True, y=True, alpha=0.25)
        self.path_plot.setLabel("bottom", "X, m")
        self.path_plot.setLabel("left", "Y, m")
        self.path_plot.setTitle("Проекция траектории выбранной частицы на XY")
        splitter.addWidget(self.path_plot)
        table_splitter = QSplitter(Qt.Horizontal)
        self.table = QTableWidget()
        self.summary_table = QTableWidget()
        table_splitter.addWidget(self.table)
        table_splitter.addWidget(self.summary_table)
        table_splitter.setSizes([650, 400])
        splitter.addWidget(table_splitter)
        splitter.setSizes([350, 300])
        root.addWidget(splitter, 1)

    def set_dataset(self, frame: pd.DataFrame | None) -> None:
        self.dataset = frame
        self.derived = None
        self.summary = None
        self.particle_select.clear()
        self.export_button.setEnabled(False)
        self.id_col.blockSignals(True)
        self.id_col.clear()
        if frame is not None:
            self.id_col.addItems([str(c) for c in frame.columns])
        self.id_col.blockSignals(False)
        numeric_names = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]
        for combo in (self.time_col, self.x_col, self.y_col, self.z_col):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(numeric_names)
            combo.blockSignals(False)
        if frame is None:
            self.metrics_label.setText("Нет активного набора данных.")
            self.table.clear()
            self.summary_table.clear()
            self.path_plot.clear()
            return
        _set_preferred(self.id_col, ("particle_id", "particle id", "id"))
        _set_preferred(self.time_col, ("time_s", "time", "time (s)", "simulation time", "time_step", "timestep", "time step", "t"))
        _set_preferred(self.x_col, ("x", "coordinate : x", "coordinate_x"))
        _set_preferred(self.y_col, ("y", "coordinate : y", "coordinate_y"))
        _set_preferred(self.z_col, ("z", "coordinate : z", "coordinate_z"))
        self.metrics_label.setText(
            f"Набор: {len(frame):,} строк, {len(frame.columns)} столбцов. "
            "Проверьте соответствие колонок и единиц."
        )
        self.table.clear()

    def calculate(self) -> None:
        if self.dataset is None:
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте таблицу или папку Rocky.")
            return
        try:
            length_factor = self.length_unit.currentData()
            time_factor = self.time_unit.currentData()
            if length_factor is None or time_factor is None:
                raise ValueError(
                    "Укажите единицы координат и времени по настройкам исходной модели. "
                    "Программа не определяет их автоматически по названию столбцов."
                )
            self.derived = derive_particle_kinematics(
                self.dataset,
                self.id_col.currentText(),
                self.time_col.currentText(),
                self.x_col.currentText(),
                self.y_col.currentText(),
                self.z_col.currentText(),
                length_unit_to_m=float(length_factor),
                time_unit_to_s=float(time_factor),
            )
            self.summary = summarize_trajectories(
                self.derived,
                self.id_col.currentText(),
                time_col=self.time_col.currentText(),
                x_col=self.x_col.currentText(),
                y_col=self.y_col.currentText(),
                z_col=self.z_col.currentText(),
                length_unit_to_m=float(length_factor),
                time_unit_to_s=float(time_factor),
            )
            metrics = directional_transport_metrics(
                self.derived,
                transport_axis=[widget.value() for widget in self.transport_axis],
                lateral_axis=[widget.value() for widget in self.lateral_axis],
            )
            valid_ids = int(self.derived[self.id_col.currentText()].nunique())
            self.metrics_label.setText(
                f"Частиц с данными: {valid_ids:,}    "
                f"Валидных интервалов скорости: {metrics['samples']:,}\n"
                f"Средняя проекция на u: {metrics['mean_transport_velocity_m_s']:.6g} м/с    "
                f"Средняя проекция на v: {metrics['mean_lateral_velocity_m_s']:.6g} м/с    "
                f"Средний модуль скорости: {metrics['mean_speed_m_s']:.6g} м/с    "
                f"RMS скорости: {metrics['rms_speed_m_s']:.6g} м/с\n"
                f"Доля движения в направлении +X: {metrics['forward_fraction_pct']:.2f}%    "
                f"в направлении −X: {metrics['backward_fraction_pct']:.2f}%"
            )
            _fill_table(self.table, self.derived)
            _fill_table(self.summary_table, self.summary)
            ids = self.derived[self.id_col.currentText()].dropna().drop_duplicates().tolist()
            self.particle_select.blockSignals(True)
            self.particle_select.clear()
            self.particle_select.addItems([str(value) for value in ids[:10000]])
            self.particle_select.blockSignals(False)
            self.export_button.setEnabled(True)
            self._plot_selected_particle()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка анализа частиц", str(exc))

    def _plot_selected_particle(self) -> None:
        if self.derived is None or self.derived.empty:
            return
        id_name = self.id_col.currentText()
        selected_id = self.particle_select.currentText()
        if not selected_id:
            return
        values = self.derived[id_name]
        group = self.derived[values.astype(str) == selected_id]
        first_id = selected_id
        self.path_plot.clear()
        self.path_plot.plot(
            pd.to_numeric(group[self.x_col.currentText()], errors="coerce").to_numpy(dtype=float) * float(self.length_unit.currentData()),
            pd.to_numeric(group[self.y_col.currentText()], errors="coerce").to_numpy(dtype=float) * float(self.length_unit.currentData()),
            pen=pg.mkPen("#60a5fa", width=2),
            symbol="o",
            symbolSize=4,
        )
        self.path_plot.setTitle(f"Траектория частицы {first_id} (XY)")

    def export_results(self) -> None:
        if self.derived is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт кинематики", "particle_kinematics.xlsx",
            "Excel (*.xlsx);;CSV (*.csv)",
        )
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                self.derived.to_csv(path, index=False, encoding="utf-8-sig")
            else:
                with pd.ExcelWriter(path, engine="openpyxl") as writer:
                    self.derived.to_excel(writer, sheet_name="Kinematics", index=False)
                    if self.summary is not None:
                        self.summary.to_excel(writer, sheet_name="Trajectory summary", index=False)
            QMessageBox.information(self, "Экспорт", f"Результаты сохранены:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))


class VibrationAnalysisPage(QWidget):
    """FFT-based screen or geometry motion analysis."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset: pd.DataFrame | None = None
        self.result: dict | None = None

        root = QVBoxLayout(self)
        hint = QLabel(
            "Выберите временной ряд перемещения точки короба, сита или геометрии. "
            "FFT предполагает равномерную временную дискретизацию; при нарушении "
            "условия приложение сообщит об этом, а не выдаст некорректную частоту."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#93c5fd;padding:8px;background:#19283c;border-radius:6px")
        root.addWidget(hint)

        form = QFormLayout()
        self.time_col = QComboBox()
        self.displacement_col = QComboBox()
        self.time_unit = QComboBox()
        self.time_unit.addItem("Выберите единицы…", None)
        self.time_unit.addItem("s", 1.0)
        self.time_unit.addItem("ms", 1e-3)
        self.time_unit.addItem("min", 60.0)
        self.length_unit = QComboBox()
        self.length_unit.addItem("Выберите единицы…", None)
        self.length_unit.addItem("m", 1.0)
        self.length_unit.addItem("mm", 1e-3)
        self.length_unit.addItem("cm", 1e-2)
        form.addRow("Время", self.time_col)
        form.addRow("Перемещение по выбранной оси", self.displacement_col)
        form.addRow("Единица времени", self.time_unit)
        form.addRow("Единица перемещения", self.length_unit)
        root.addLayout(form)

        row = QHBoxLayout()
        self.calculate_button = QPushButton("Выполнить частотный анализ")
        self.calculate_button.clicked.connect(self.calculate)
        row.addWidget(self.calculate_button)
        row.addStretch()
        root.addLayout(row)

        self.result_label = QLabel("Ожидание данных.")
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("font-size:12pt;padding:10px;background:#19283c;border-radius:6px")
        root.addWidget(self.result_label)

        splitter = QSplitter(Qt.Vertical)
        self.signal_plot = pg.PlotWidget()
        self.signal_plot.setBackground("#172438")
        self.signal_plot.showGrid(x=True, y=True, alpha=0.25)
        self.signal_plot.setLabel("bottom", "Время, с")
        self.signal_plot.setLabel("left", "Перемещение, м")
        self.signal_plot.setTitle("Исходный временной ряд")
        splitter.addWidget(self.signal_plot)
        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setBackground("#172438")
        self.spectrum_plot.showGrid(x=True, y=True, alpha=0.25)
        self.spectrum_plot.setLabel("bottom", "Частота, Гц")
        self.spectrum_plot.setLabel("left", "Амплитуда, м")
        self.spectrum_plot.setTitle("Односторонний амплитудный спектр")
        splitter.addWidget(self.spectrum_plot)
        splitter.setSizes([250, 250])
        root.addWidget(splitter, 1)

    def set_dataset(self, frame: pd.DataFrame | None) -> None:
        self.dataset = frame
        self.result = None
        numeric_cols = [] if frame is None else [
            str(c) for c in frame.select_dtypes(include="number").columns
        ]
        for combo in (self.time_col, self.displacement_col):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(numeric_cols)
            combo.blockSignals(False)
        if frame is None:
            self.result_label.setText("Нет активного набора данных.")
            self.signal_plot.clear()
            self.spectrum_plot.clear()
            return
        _set_preferred(self.time_col, ("time_s", "time", "time (s)", "simulation time", "t"))
        preferred = next(
            (c for c in numeric_cols if any(k in c.lower() for k in ("displacement", "coordinate", "position"))
             or c.strip().lower() in {"x", "y", "z"}),
            None,
        )
        if preferred is None:
            preferred = next(
                (c for c in numeric_cols if c != self.time_col.currentText()),
                None,
            )
        if preferred is not None:
            self.displacement_col.setCurrentText(preferred)
        self.result_label.setText(
            f"Набор: {len(frame):,} строк. Выберите временной ряд перемещения."
        )

    def calculate(self) -> None:
        if self.dataset is None:
            QMessageBox.information(self, "Нет данных", "Сначала импортируйте временной ряд.")
            return
        from rocky_advanced.core.particle_analysis import vibration_spectrum_metrics
        try:
            t = pd.to_numeric(self.dataset[self.time_col.currentText()], errors="coerce").to_numpy(dtype=float)
            x = pd.to_numeric(self.dataset[self.displacement_col.currentText()], errors="coerce").to_numpy(dtype=float)
            time_factor = self.time_unit.currentData()
            length_factor = self.length_unit.currentData()
            if time_factor is None or length_factor is None:
                raise ValueError(
                    "Укажите единицы временного ряда и перемещения по настройкам исходной модели. "
                    "Программа не определяет их автоматически по названию столбцов."
                )
            time_factor = float(time_factor)
            length_factor = float(length_factor)
            self.result = vibration_spectrum_metrics(
                t, x, time_unit_to_s=time_factor, length_unit_to_m=length_factor
            )
            mask = np.isfinite(t) & np.isfinite(x)
            ts = t[mask] * time_factor
            xs = x[mask] * length_factor
            order = np.argsort(ts)
            ts, xs = ts[order], xs[order]
            signal = xs - xs.mean()
            window = np.hanning(len(signal))
            fft_values = np.fft.rfft(signal * window)
            frequencies = np.fft.rfftfreq(len(signal), d=float(np.median(np.diff(ts))))
            amplitudes = 2.0 * np.abs(fft_values) / max(float(window.sum()), np.finfo(float).eps)
            if len(amplitudes):
                amplitudes[0] = 0.0
            self.signal_plot.clear()
            self.signal_plot.plot(ts, xs, pen=pg.mkPen("#60a5fa", width=2))
            self.spectrum_plot.clear()
            self.spectrum_plot.plot(frequencies, amplitudes, pen=pg.mkPen("#34d399", width=2))
            r = self.result
            self.result_label.setText(
                f"Доминирующая частота: {r['dominant_frequency_hz']:.6g} Гц    "
                f"Амплитуда: {r['displacement_amplitude_m']:.6g} м    "
                f"Ускорение: {r['peak_acceleration_m_s2']:.6g} м/с²\n"
                f"Коэффициент динамичности K = A·(2πf)²/g: "
                f"{r['dynamic_coefficient']:.6g}    "
                f"RMS перемещения: {r['displacement_rms_m']:.6g} м    "
                f"Разброс шага дискретизации: {r['sampling_jitter_pct']:.3g}%"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка частотного анализа", str(exc))
