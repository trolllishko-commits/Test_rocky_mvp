import sys
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QLabel, QPushButton, QTabWidget, QTextEdit
from PySide6.QtCore import Qt

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rocky DEM Advanced — MVP")
        self.resize(1100, 720)
        tabs = QTabWidget()
        overview = QWidget()
        layout = QVBoxLayout(overview)
        title = QLabel("Rocky DEM Advanced")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 28px; font-weight: 600; padding: 24px;")
        subtitle = QLabel("Инженерная платформа постпроцессинга • демонстрационный режим")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("font-size: 14px; color: #64748b;")
        status = QLabel("Расчёт Rocky DEM не подключён")
        status.setAlignment(Qt.AlignCenter)
        status.setStyleSheet("padding: 18px; background: #fff3cd; border-radius: 8px;")
        info = QLabel("Здесь будут доступны анализ частиц, контактов, потоков, смешивания и сравнение расчётов.")
        info.setWordWrap(True)
        info.setAlignment(Qt.AlignCenter)
        layout.addStretch()
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(status)
        layout.addWidget(info)
        layout.addStretch()
        tabs.addTab(overview, "Обзор")
        for name in ("3D-анализ", "Инженерный анализ", "Сравнение", "Отчёты"):
            page = QTextEdit()
            page.setReadOnly(True)
            page.setPlainText("Модуль подготовлен для дальнейшей разработки.\n\nДля работы с данными потребуется экспорт из Rocky DEM через официальный PrePost Scripting API.")
            tabs.addTab(page, name)
        self.setCentralWidget(tabs)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
