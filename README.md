# Rocky DEM Advanced — Engineering Post-Processing

Desktop-платформа для инженерной обработки результатов Ansys Rocky DEM 2025 R1 SP00.

## Реализовано в версии 0.2
- Импорт CSV, XLSX, Parquet и Feather.
- Загрузка папки экспорта Rocky с manifest.json.
- Графики временных рядов и предварительный просмотр таблиц.
- Описательная статистика, контроль пропусков.
- Расчёт гранулометрического распределения по выбранной колонке.
- CV смешивания по колонке измерений состава.
- Ядро расчёта RTD, контактной координации и сравнения временных рядов.
- Read-only PrePost bridge для экспорта кривых, доступных через RAParticles.GetCurveNames/GetNumpyCurve.

## Подключение Rocky DEM 2025 R1
Скопируйте `rocky_bridge/script_rocky_advanced_export.py` в каталог пользовательских PrePost Scripts Rocky и выполните из панели PrePost Scripts. Скрипт использует объект `app`, предоставляемый Rocky, и сохраняет CSV/manifest в `~/Rocky_Advanced_Export`.

Экспорт кривых не равен полному экспорту всех частиц или контактов. Для расширения экспорта необходимы подтверждённые доступные сущности и поля конкретного проекта. Скрипт работает в режиме чтения.

## Запуск из исходников
Python 3.10+; `pip install -e .`; затем `rocky-advanced`.

## EXE для Windows 11
После успешного запуска workflow откройте GitHub Actions и скачайте artifact `RockyDEMAdvanced-Windows11-x64`.
