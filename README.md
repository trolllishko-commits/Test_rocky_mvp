# Rocky DEM Advanced — Engineering Post-Processing

Windows desktop-платформа постпроцессинга результатов Ansys Rocky DEM 2025 R1 SP00. Приложение не запускает DEM-расчёты и не изменяет исходные проекты Rocky.

## Текущее состояние
Проект находится в активной разработке. Текущая ветка содержит GUI MVP, импорт таблиц, базовые расчёты и расширенную основу архитектуры.

### Реализовано в коде
- Импорт CSV, XLSX, Parquet и Feather; импорт папки с CSV и manifest.json.
- Обзор данных, графики временных рядов, предварительный просмотр, описательная статистика.
- Расчёт PSD по выбранному столбцу, CV смешивания, базовые функции RTD и контактной координации.
- Модуль метаданных полей с provenance: available / derived / missing.
- Потоковое чтение CSV chunk-by-chunk и пакетное чтение Parquet.
- JSON-манифест проекта и экспорт табличного Excel-отчёта.
- Read-only PrePost bridge: кривые частиц и контактов, если они доступны в конкретном расчёте; инвентаризация grid functions.

## Rocky DEM 2025 R1 SP00
Подтверждённые точки API и ограничения описаны в [docs/ROCKY_API_2025_R1_SP00.md](docs/ROCKY_API_2025_R1_SP00.md). Bridge запускается внутри Rocky через PrePost Scripts и сохраняет данные в `~/Rocky_Advanced_Export`.

Важно: наличие API-метода не означает, что соответствующие результаты присутствуют в конкретном проекте. Контактные данные зависят от настроек сбора контактов. Полные истории частиц, контактов и сил не объявляются доступными без фактической проверки.

## Установка из исходников
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m rocky_advanced.app
```

## Тесты
```powershell
python -m pytest -q
```

## Windows EXE
GitHub Actions запускает тесты, затем собирает `RockyDEMAdvanced.exe` как artifact `RockyDEMAdvanced-Windows11-x64`. EXE требует проверки на целевой Windows 11 и реальных данных Rocky до промышленного применения.

## Планируемые следующие этапы
1. Particle snapshots / trajectories на основе подтверждённых полей RAParticle и IterParticles.
2. Grid function arrays с выбором timestep, единиц и lazy loading.
3. 3D viewer, фильтры и сечения.
4. RTD, mixing, segregation и contact network на проверенных исходных полях.
5. Сравнение расчётов, PDF/Excel отчёты, нагрузочные тесты на миллионах частиц.
