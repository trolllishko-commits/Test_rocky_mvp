# Rocky DEM 2025 R1 SP00 — подтверждённые точки интеграции

Источник: Ansys DevRelDocs, PrePost Scripting 2025 R1 SP00:
https://github.com/ansys/DevRelDocs/tree/main/docs/rocky/prepost-scripting/versions/2025.R1.SP00

## Получение объектов и результатов

Документация Getting Started подтверждает контекст выполнения PrePost Script:

    study = app.GetStudy()
    particles = study.GetParticles()

Для RAParticles документированы:
- GetCurveNames(simulation_name=None)
- GetNumpyCurve(curve_name, unit=None, realization=None) — возвращает пару NumPy-массивов (время, значение)
- GetGridFunctionNames(...)
- GetGridFunction(name, ...)
- GetTimeSet()
- IterParticles(time_step)
- GetNumberOfParticles(time_step)

Getting Started показывает чтение координат объектов частиц:

    for particle in particles.IterParticles(time_step=10):
        print(particle.x, particle.y, particle.z)

Для получения Grid Function и массива приводится пример:

    velocity = particles.GetGridFunction("Absolute Translational Velocity")
    values = velocity.GetArray(time_step=10)

Для RAStudy документированы GetContactData(), GetParticles(), GetTimeSet(), HasResults(), RefreshResults().

Для RAContactData подтверждены кривые и Grid Functions, включая GetCurveNames, GetNumpyCurve, GetGridFunctionNames, GetGridFunction, а также состояние сбора контактов через GetCollectContactsData() / IsCollectContactsDataEnabled().

Для траекторий API содержит RATrajectoryProcess. Перед анализом требуется настроить SetStartingTimeStep(), SetNumberOfTimeSteps(), SetParticleStride() и вызвать UpdateParticlesSelection().

## Принцип экспорта

Bridge запускается внутри Rocky через PrePost Scripts и работает в режиме read-only. Он:
- экспортирует только кривые, реально перечисленные GetCurveNames();
- записывает список Grid Functions из GetGridFunctionNames();
- выгружает координатные snapshots через IterParticles(time_step);
- может по отдельной настройке выгружать массивы частиц и контактов через GetGridFunction(...).GetArray(time_step=...);
- сохраняет manifest.json с перечнем файлов, полей, режимом экспорта и предупреждениями.

## Ограничения реализации

- Наличие метода в API не гарантирует, что соответствующий результат сохранён в конкретном расчёте.
- Grid Function проверяется по фактическому списку GetGridFunctionNames() и доступности массива на выбранном timestep.
- Контактные данные могут отсутствовать, если сбор Contacts data не был включён перед расчётом. Выгрузка больших contact arrays выключена по умолчанию.
- Экспорт кривых не является экспортом полной истории каждой частицы.
- IterParticles(time_step) и координаты particle.x/y/z подтверждены документацией. Стабильный уникальный ID частицы в использованной документации не подтверждён. Bridge пробует найти ID в runtime-объекте, но помечает это как непроверенную возможность. particle_index — индекс в пределах одного snapshot и не может использоваться для сопоставления частиц между шагами.
- Преобразование объекта timestep в числовое время зависит от доступного runtime-представления. Если время не извлекается, оно остаётся пустым; приложение не должно строить временные зависимости по номеру строки или индексу частицы.
- Единицы координат и полей нужно проверять для конкретного проекта. Внутренние единицы Rocky могут отличаться от единиц отображения в интерфейсе.
- Внешнее приложение не управляет Rocky и не изменяет исходный проект.

## Приложение RAModule и пользовательский GUI

RAModule / RAModuleCollection в этой API-версии позволяют получать существующие элементы дерева Modules, читать/изменять их свойства, включать/выключать и получать объект выходных данных через GetOutputObject(). Документация этих классов не описывает создание нового встроенного GUI-модуля с нуля. Поэтому текущая архитектура — внешнее read-only Python-приложение плюс отдельный bridge внутри Rocky.

## Протокол данных

Экспорт формирует CSV и JSON manifest. Каждое поле описывается provenance:
- available — непосредственно получено из Rocky;
- derived — вычислено приложением;
- missing — недоступно в текущем расчёте/экспорте.

Единицы, timestep, realization и исходный объект сохраняются в метаданных, когда они доступны.
