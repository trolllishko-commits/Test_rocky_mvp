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

Getting Started показывает чтение объектов частиц:

    for particle in particles.IterParticles(time_step=10):
        print(particle.x, particle.y, particle.z)

Документация RAParticles также перечисляет поля объекта, возвращаемого IterParticles: size, x_axis, y_axis, z_axis и orientation_angle. Bridge экспортирует их как необязательные runtime-поля, когда они доступны. Единицы и физическая трактовка не предполагаются автоматически.

Официальный пример получения Grid Function использует ITimeStep из GetTimeSet():

    time_set = particles.GetTimeSet()
    velocity = particles.GetGridFunction("Absolute Translational Velocity")
    values = velocity.GetArray(time_step=time_set[10])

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
- Grid Function проверяется по фактическому списку GetGridFunctionNames() и доступности массива на выбранном timestep. Для GetArray используется соответствующий объект ITimeStep из GetTimeSet(), как в официальном примере API.
- Контактные данные могут отсутствовать, если сбор Contacts data не был включён перед расчётом. Выгрузка больших contact arrays выключена по умолчанию.
- Экспорт кривых не является экспортом полной истории каждой частицы.
- IterParticles(time_step) и поля particle.x/y/z/size/x_axis/y_axis/z_axis/orientation_angle перечислены в документации. Поля size/orientation экспортируются как необязательные runtime-значения; их единицы и трактовка должны проверяться для конкретного типа частиц. Стабильный уникальный ID не подтверждён как общее поле итератора: bridge пробует найти ID в runtime-объекте, но помечает его как непроверенную возможность. particle_index — индекс в пределах одного snapshot и не может использоваться для сопоставления частиц между шагами.
- Преобразование объекта timestep в числовое время зависит от доступного runtime-представления. Если время не извлекается, оно остаётся пустым; приложение не должно строить временные зависимости по номеру строки или индексу частицы.
- Единицы координат и полей нужно проверять для конкретного проекта. Внутренние единицы Rocky могут отличаться от единиц отображения в интерфейсе.
- Внешнее приложение не управляет Rocky и не изменяет исходный проект.

## Приложение RAModule и пользовательский GUI

RAModule / RAModuleCollection в этой API-версии позволяют получать существующие элементы дерева Modules, читать/изменять их свойства, включать/выключать и получать объект выходных данных через GetOutputObject(). Документация этих классов не описывает создание нового встроенного GUI-модуля с нуля. Поэтому текущая архитектура — внешнее read-only Python-приложение плюс отдельный bridge внутри Rocky.

## Текущая выгрузка bridge

При включённом экспорте snapshots bridge пишет `time_step_index`, `time`, `particle_index`, опциональный runtime ID, `x/y/z` и доступные runtime-поля `size`, `x_axis`, `y_axis`, `z_axis`, `orientation_angle`. `time` и координаты записываются без преобразования; единицы остаются нативными единицами исходного проекта. Контактные и particle Grid Function arrays выключены по умолчанию и включаются отдельными настройками скрипта.

## Протокол данных

Экспорт формирует CSV и JSON manifest. Каждое поле описывается provenance:
- available — непосредственно получено из Rocky;
- derived — вычислено приложением;
- missing — недоступно в текущем расчёте/экспорте.

Единицы, timestep, realization и исходный объект сохраняются в метаданных, когда они доступны.
