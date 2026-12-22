# Rocky DEM 2025 R1 SP00 — подтверждённые точки интеграции

Источник: предоставленная документация Rocky DEM 2025 R1 SP00 (архив 2025.R1.SP00.zip).

## Получение объектов и результатов
Документация Getting Started подтверждает следующий контекст выполнения PrePost Script:
```python
study = app.GetStudy()
particles = study.GetParticles()
```
Для RAParticles документированы:
- `GetCurveNames(simulation_name=None)`
- `GetNumpyCurve(curve_name, unit=None, realization=None)` — возвращает пару NumPy-массивов (время, значение)
- `GetGridFunctionNames(...)`
- `GetGridFunction(name, ...)`
- `GetTimeSet()`
- `IterParticles(time_step)`
- `GetNumberOfParticles(time_step)`

Для RAStudy документированы `GetContactData()`, `GetParticles()`, `GetTimeSet()`, `HasResults()`, `RefreshResults()`.

Для RAContactData документация подтверждает API кривых и grid functions, включая `GetCurveNames`, `GetNumpyCurve`, `GetGridFunctionNames`, `GetGridFunction`, а также состояние сбора контактов через `GetCollectContactsData()` / `IsCollectContactsDataEnabled()`.

## Ограничения реализации
- Наличие метода в API не гарантирует, что соответствующий результат сохранён в конкретном расчёте.
- Grid function необходимо проверять по фактическому списку `GetGridFunctionNames()` и доступности массива на выбранном timestep.
- Контактные данные могут отсутствовать, если сбор контактов не был включён для расчёта.
- Экспорт кривых не является экспортом полной истории каждой частицы.
- `IterParticles(time_step)` документирован; поля конкретного объекта частицы должны проверяться в установленной версии Rocky и на реальном проекте до объявления их экспортируемыми.
- Внешнее приложение не управляет Rocky и не изменяет исходный проект.

## Планируемый протокол обмена
Экспорт формирует CSV/NPZ/Parquet и JSON manifest. Каждое поле описывается provenance: `available` (получено из Rocky), `derived` (вычислено приложением), `missing` (недоступно). Единицы, timestep, realization и исходный объект сохраняются в метаданных.
