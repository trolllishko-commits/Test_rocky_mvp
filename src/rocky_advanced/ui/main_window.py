from __future__ import annotations
from pathlib import Path
import sys
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QFileDialog,QMessageBox,QTabWidget,QComboBox,QTableWidget,QTableWidgetItem,QSplitter,QFrame,QStatusBar,QSpinBox,QFormLayout)
from rocky_advanced.core.analysis import numeric_summary,size_distribution,mixing_metrics,time_column
from rocky_advanced.core.io import read_table,load_export_folder
from rocky_advanced.ui.analysis_pages import ParticleAnalysisPage,VibrationAnalysisPage
from rocky_advanced.ui.flow_analysis_page import FlowAnalysisPage
from rocky_advanced.ui.contact_analysis_page import ContactAnalysisPage
from rocky_advanced.ui.screening_analysis_page import ScreeningAnalysisPage

STYLE="""
QMainWindow,QWidget{background:#101827;color:#e5e7eb;font-family:Segoe UI;font-size:10pt}
QTabWidget::pane{border:1px solid #29384d;border-radius:8px}
QTabBar::tab{background:#1b293d;padding:10px 18px;margin-right:3px;border-top-left-radius:6px;border-top-right-radius:6px}
QTabBar::tab:selected{background:#2563eb;color:white}
QPushButton{background:#24344b;border:1px solid #40536d;border-radius:6px;padding:8px 13px}
QPushButton:hover{background:#314968}
QComboBox,QSpinBox,QTableWidget{background:#172438;border:1px solid #35465e;padding:5px}
QHeaderView::section{background:#26374d;padding:6px;border:0}
QFrame#metric{background:#19283c;border:1px solid #30445e;border-radius:8px}
"""
class MainWindow(QMainWindow):
 def __init__(self):
  super().__init__();self.setWindowTitle("Rocky DEM Advanced | Engineering Post-Processing");self.resize(1500,950);self.setMinimumSize(1100,700)
  self.tables={};self.active=None;self.manifest={};self._menus();self._ui();self._demo();self.statusBar().showMessage("Демо-данные. Импортируйте экспорт Rocky для инженерного анализа.")
 def _menus(self):
  m=self.menuBar().addMenu("Файл");a=QAction("Импорт таблицы…",self);a.triggered.connect(self.open_file);m.addAction(a);a=QAction("Импорт папки Rocky…",self);a.triggered.connect(self.open_folder);m.addAction(a);a=QAction("Экспорт активной таблицы…",self);a.triggered.connect(self.save_table);m.addAction(a)
 def _ui(self):
  root=QWidget();v=QVBoxLayout(root);head=QHBoxLayout();brand=QLabel("ROCKY <span style='color:#60a5fa'>ADVANCED</span>");brand.setTextFormat(Qt.RichText);brand.setStyleSheet("font-size:20pt;font-weight:700");head.addWidget(brand);head.addWidget(QLabel("Набор:"));self.dataset_selector=QComboBox();self.dataset_selector.currentTextChanged.connect(self.select_dataset);self.dataset_selector.setMinimumWidth(220);head.addWidget(self.dataset_selector);head.addStretch();self.source=QLabel("DEMO DATA");self.source.setStyleSheet("color:#fbbf24;padding:8px");head.addWidget(self.source)
  for label,fn in (("Открыть файл",self.open_file),("Импорт Rocky",self.open_folder),("Экспорт",self.save_table)):
   b=QPushButton(label);b.clicked.connect(fn);head.addWidget(b)
  v.addLayout(head);self.tabs=QTabWidget();v.addWidget(self.tabs,1)
  self.overview=QWidget();ov=QVBoxLayout(self.overview);cards=QHBoxLayout();self.metrics=[]
  for label in ("Строки","Среднее","Станд. отклонение","Пропуски"):
   f=QFrame();f.setObjectName("metric");z=QVBoxLayout(f);z.addWidget(QLabel(label));val=QLabel("—");val.setStyleSheet("font-size:20pt;font-weight:700");z.addWidget(val);cards.addWidget(f);self.metrics.append(val)
  ov.addLayout(cards);row=QHBoxLayout();row.addWidget(QLabel("Показатель"));self.series=QComboBox();self.series.currentTextChanged.connect(self.plot_series);row.addWidget(self.series);row.addStretch();ov.addLayout(row)
  split=QSplitter(Qt.Vertical);self.chart=pg.PlotWidget();self.chart.showGrid(x=True,y=True,alpha=.25);self.chart.setBackground("#172438");split.addWidget(self.chart);self.preview=QTableWidget();self.preview.setAlternatingRowColors(True);split.addWidget(self.preview);split.setSizes([500,260]);ov.addWidget(split,1);self.tabs.addTab(self.overview,"Обзор")
  self.stats_page=QWidget();sl=QVBoxLayout(self.stats_page);self.stats_table=QTableWidget();sl.addWidget(QLabel("Описательная статистика и контроль качества данных"));sl.addWidget(self.stats_table);self.tabs.addTab(self.stats_page,"Статистика")
  self.size_page=QWidget();sz=QVBoxLayout(self.size_page);form=QHBoxLayout();form.addWidget(QLabel("Колонка размера"));self.size_col=QComboBox();form.addWidget(self.size_col);form.addWidget(QLabel("Интервалы"));self.bins=QSpinBox();self.bins.setRange(5,200);self.bins.setValue(30);form.addWidget(self.bins);btn=QPushButton("Рассчитать распределение");btn.clicked.connect(self.calc_size);form.addWidget(btn);sz.addLayout(form);self.size_table=QTableWidget();sz.addWidget(self.size_table);self.tabs.addTab(self.size_page,"Гранулометрия")
  self.mix_page=QWidget();mx=QVBoxLayout(self.mix_page);mf=QFormLayout();self.mix_col=QComboBox();mf.addRow("Колонка концентрации / состава",self.mix_col);mb=QPushButton("Рассчитать CV смешивания");mb.clicked.connect(self.calc_mix);mf.addRow(mb);mx.addLayout(mf);self.mix_result=QLabel("Выберите колонку с измерениями состава смеси.");self.mix_result.setStyleSheet("font-size:16pt;padding:20px");mx.addWidget(self.mix_result);mx.addStretch();self.tabs.addTab(self.mix_page,"Смешивание")
  self.compare_page=QWidget();cp=QVBoxLayout(self.compare_page);self.compare_note=QLabel("Загрузите второй CSV/XLSX через меню импорта сравнения в следующем обновлении. Сейчас доступен импорт одного набора данных.");self.compare_note.setWordWrap(True);cp.addWidget(self.compare_note);self.tabs.addTab(self.compare_page,"Сравнение")
  self.particle_page=ParticleAnalysisPage();self.tabs.addTab(self.particle_page,"Движение частиц")
  self.vibration_page=VibrationAnalysisPage();self.tabs.addTab(self.vibration_page,"Вибрации и FFT")
  self.flow_page=FlowAnalysisPage();self.tabs.addTab(self.flow_page,"Потоки и RTD")
  self.contact_page=ContactAnalysisPage();self.tabs.addTab(self.contact_page,"Контакты")
  self.screening_page=ScreeningAnalysisPage();self.tabs.addTab(self.screening_page,"Кривая разделения")
  self.report_page=QWidget();rp=QVBoxLayout(self.report_page);rp.addWidget(QLabel("Экспорт исходной таблицы и статистики доступен через меню Файл. Инженерные отчёты будут расширяться по мере добавления проверенных расчётных модулей."));rp.addStretch();self.tabs.addTab(self.report_page,"Отчёты")
  self.setCentralWidget(root);self.setStatusBar(QStatusBar())
 def _demo(self):
  import numpy as np
  t=np.linspace(0,10,201);self.tables={"Демонстрационные временные ряды":pd.DataFrame({"Time_s":t,"Particle_Count":10000+400*np.sin(t),"Mean_Velocity_m_s":1.5+.25*np.sin(t*1.3),"Kinetic_Energy_J":800+80*np.cos(t*.7)})};self.active=next(iter(self.tables));self.refresh()
 def open_file(self):
  p,_=QFileDialog.getOpenFileName(self,"Импорт данных Rocky","","Data (*.csv *.xlsx *.xls *.parquet *.feather)")
  if not p:return
  try:self.tables[Path(p).stem]=read_table(p);self.active=Path(p).stem;self.refresh();self.source.setText("IMPORTED DATA");self.statusBar().showMessage(f"Импортировано: {p}")
  except Exception as e:QMessageBox.critical(self,"Ошибка импорта",str(e))
 def open_folder(self):
  p=QFileDialog.getExistingDirectory(self,"Папка экспорта Rocky")
  if not p:return
  try:
   self.tables,self.manifest=load_export_folder(p);self.active=next(iter(self.tables));self.refresh();self.source.setText("ROCKY PREPOST EXPORT");self.statusBar().showMessage(f"Загружено таблиц: {len(self.tables)}. Папка: {p}")
   if self.manifest.get("warnings"):QMessageBox.warning(self,"Предупреждения экспорта","\\n".join(self.manifest["warnings"]))
  except Exception as e:QMessageBox.critical(self,"Ошибка импорта Rocky",str(e))
 def save_table(self):
  if self.active is None:return
  p,_=QFileDialog.getSaveFileName(self,"Экспорт таблицы","analysis_export.csv","CSV (*.csv);;Excel (*.xlsx)")
  if not p:return
  try:
   df=self.tables[self.active];df.to_excel(p,index=False) if p.lower().endswith(".xlsx") else df.to_csv(p,index=False,encoding="utf-8-sig");self.statusBar().showMessage("Экспорт завершён: "+p)
  except Exception as e:QMessageBox.critical(self,"Ошибка экспорта",str(e))
 def refresh(self):
  if self.active not in self.tables:return
  self.dataset_selector.blockSignals(True);self.dataset_selector.clear();self.dataset_selector.addItems(list(self.tables));self.dataset_selector.setCurrentText(self.active);self.dataset_selector.blockSignals(False)
  df=self.tables[self.active];nums=df.select_dtypes(include="number").columns.tolist();self.metrics[0].setText(f"{len(df):,}");self.metrics[1].setText(f"{df[nums[0]].mean():.4g}" if nums else "—");self.metrics[2].setText(f"{df[nums[0]].std():.4g}" if nums else "—");self.metrics[3].setText(str(int(df.isna().sum().sum())))
  for combo in (self.series,self.size_col,self.mix_col):combo.blockSignals(True);combo.clear();combo.addItems(nums);combo.blockSignals(False)
  self.preview.setRowCount(min(150,len(df)));self.preview.setColumnCount(len(df.columns));self.preview.setHorizontalHeaderLabels([str(c) for c in df.columns])
  for i in range(min(150,len(df))):
   for j,c in enumerate(df.columns):self.preview.setItem(i,j,QTableWidgetItem(str(df.iloc[i,j])))
  self.preview.resizeColumnsToContents();st=numeric_summary(df);self.stats_table.setRowCount(len(st));self.stats_table.setColumnCount(len(st.columns));self.stats_table.setHorizontalHeaderLabels([str(c) for c in st.columns])
  for i in range(len(st)):
   for j,c in enumerate(st.columns):self.stats_table.setItem(i,j,QTableWidgetItem(str(st.iloc[i,j])))
  self.stats_table.resizeColumnsToContents();self.plot_series(self.series.currentText())
  self.particle_page.set_dataset(df);self.vibration_page.set_dataset(df);self.flow_page.set_dataset(df);self.contact_page.set_dataset(df);self.screening_page.set_dataset(df)
 def select_dataset(self,name):
  if name in self.tables and name!=self.active:self.active=name;self.refresh()
 def plot_series(self,name):
  self.chart.clear();df=self.tables.get(self.active)
  if df is None or name not in df:return
  tc=time_column(df);x=pd.to_numeric(df[tc],errors="coerce").to_numpy() if tc else range(len(df));y=pd.to_numeric(df[name],errors="coerce").to_numpy();self.chart.plot(x,y,pen=pg.mkPen("#60a5fa",width=2));self.chart.setLabel("bottom",tc or "Sample");self.chart.setLabel("left",name)
 def calc_size(self):
  name=self.size_col.currentText()
  if not name:return
  from rocky_advanced.core.analysis import size_distribution
  d=size_distribution(self.tables[self.active][name],self.bins.value());self._fill_table(self.size_table,d)
 def calc_mix(self):
  name=self.mix_col.currentText()
  if not name:return
  r=mixing_metrics(self.tables[self.active][name]);self.mix_result.setText(f"N = {r['samples']}    Mean = {r['mean']:.5g}    SD = {r['std']:.5g}    CV = {r['cv_pct']:.3f}%")
 def _fill_table(self,w,df):
  w.setRowCount(len(df));w.setColumnCount(len(df.columns));w.setHorizontalHeaderLabels([str(c) for c in df.columns])
  for i in range(len(df)):
   for j,c in enumerate(df.columns):w.setItem(i,j,QTableWidgetItem(str(df.iloc[i,j])))
  w.resizeColumnsToContents()
def run():
 app=QApplication.instance() or QApplication(sys.argv);app.setStyleSheet(STYLE);w=MainWindow();w.show();app.exec()
