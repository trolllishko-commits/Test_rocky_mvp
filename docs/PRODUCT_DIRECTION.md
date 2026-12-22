# Product direction — universal simulation post-processing

## Product principle

Rocky DEM Advanced is a general-purpose exploration and post-processing environment for numerical simulation results, with an initial adapter for Ansys Rocky DEM 2025 R1 SP00. It must not be organized around a single machine, material, or engineering discipline.

The primary workflow is deliberately centered on one physical calculation:

1. Open one Rocky project/result export.
2. Inspect the calculation setup, saved time points, available entities, fields, and units.
3. Check that the exported fields are physically meaningful and correctly associated with particles, contacts, and time steps.
4. Build a reusable, non-destructive processing pipeline for this run.
5. Explore the particle system spatially and temporally.
6. Query, calculate, plot, and export selected results from this run.
7. Apply an engineering analysis only when its required source data and assumptions are satisfied.

## Evidence from users and analogous software

### Requests and friction visible in public discussions

- Rocky users ask how to export particle contact coordinates, overlap, normal force, and tangential force; the answer requires enabling the relevant contact collection and reading contact Grid Functions at a time step. This makes contact-data availability and its prerequisites important parts of the product, not an implicit assumption. Source: https://innovationspace.ansys.com/forum/forums/topic/how-to-export-contact-properties-from-my-rocky-dem-simulation/
- Users ask how to extract particle coordinate fields for spatial stratification analysis, often after defining planes in the model. Source: https://innovationspace.ansys.com/forum/forums/topic/how-to-export-plot-the-y-coordinate-data-of-particles/
- Users report difficulty analyzing a sample of particles through a time-dependent sub-process and creating derived plots such as energy spectra. Source: https://innovationspace.ansys.com/forum/forums/topic/post-processing-particle-group-in-ansys-rocky/
- Other Rocky discussions show that complex particle representations can expose different coordinate/shape components depending on the model settings, so entity identity and data meaning need to be visible. Source: https://innovationspace.ansys.com/forum/forums/topic/how-to-export-the-centroid-co-ordinate-and-direction-cosines-of-flexible-fiber/
- Rocky's Export Toolbox already provides export templates, time filters/statistics, multiple data scopes, and batch execution. These are baseline workflow expectations. Source: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/dem_scripts/ch04s01.html

### Interaction patterns worth adopting

- **EDEM Analyst:** a persistent model tree, central 3D viewer, context-sensitive settings, selection tools, clipping, playback, graphs, and export. Its selections can be used to display, color, plot, or export the same subset. Source: https://help.altair.com/EDEM/topics/edem_analyst/edem_analyst_c.htm and https://help.altair.com/2023/EDEM/Analyst/AnalystTree-Setup_Selections.htm
- **OVITO:** a non-destructive sequence of processing modifiers, data inspection tables, expression-based filters, and interactive particle selection. Source: https://docs.ovito.org/usage/pipeline.html and https://www.ovito.org/manual/reference/data_inspector/particles.html
- **ParaView:** dockable pipeline browser and properties/information panels next to a central viewport. Source: https://docs.paraview.org/en/latest/UsersGuide/introduction.html
- **Tecplot / EnSight:** reusable graph and plot layouts, queries, annotations, multiple views, and transient time controls. Sources: https://tecplot.azureedge.net/products/360/current/help/users_manual/introduction.html and https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/ensight_ht/ch110s01.html

## Product architecture

### Core workspace

- Project Explorer: all loaded files, datasets, and data entities.
- Processing Pipeline: ordered filters and future modifiers; steps can be enabled/disabled, removed, saved, loaded, and reused.
- Spatial Selections: reusable box, sphere, cylinder, and plane half-space regions for point/particle datasets.
- Spatial View: 3D particle/point cloud display, numeric and categorical field coloring, point-size mapping, camera control, and STL surface overlay with explicit scale; CAD assemblies, clipping, and picking remain future work.
- Plot Workspace: generic XY plots, multiple curves, derived values, plot layouts, and export.
- Data Inspector: tabular access to the data currently selected in the pipeline/time step.
- Properties / Information: field types, row counts, missing values, numeric ranges, units and provenance when known.
- Time Controller: explicit numeric time-field selection, step navigation, and playback for transient datasets.
- Export Presets: repeatable field/entity/time selections, time-window filtering, and batch export.
- Workspace Sessions: reopen source-linked datasets with their Pipelines, active dataset/time field, current tab, and dock layout.
- Multi-curve plots: display several physical quantities from the same calculation against a shared time or spatial coordinate.


### Optional analysis tools

Analysis functions must be discoverable and modular. They should consume declared input fields, state their assumptions and units, and return a result table/curve plus metadata. A tool should be disabled or report missing prerequisites when required source data is absent.

Examples of generally useful DEM tools include particle tracking, contact statistics, size distributions, residence-time analysis, and mixing/segregation measures. Domain-specific classification, equipment-specific performance metrics, and coupled-physics workflows belong in optional extensions, not in the default application navigation.

### Workspace persistence

A workspace session is a versioned JSON manifest. It stores source file/folder references rather than copying potentially large simulation data, plus per-dataset Pipeline recipes and selected UI state. Files/folders must remain accessible at the recorded paths. Missing sources are reported during restore; a restore is assembled off the GUI thread and replaces the current project only after at least one source has loaded.

## Data integrity and performance requirements

- Source datasets are immutable. Filters and derived fields are a separate pipeline layer.
- Every displayed/computed field records whether it is source data, derived data, or unavailable; units and source entity are retained where known. Unknown units are not inferred from column names, and conversions require explicit user input.
- The application must never infer a stable particle ID from row order or snapshot index.
- Contact and trajectory availability depends on what the simulation saved. The UI must explain missing prerequisites.
- Avoid loading full transient histories into UI table widgets. Use bounded previews, column inspection, and chunked/lazy data access for large files.
- Keep source-specific adapters separate from the analysis core. The first adapter is Rocky PrePost; CSV/Excel/Parquet remain generic exchange formats.

## Current implementation focus

This release focuses on the foundation: project navigation, a dockable engineering workspace, 3D particle snapshots with STL equipment overlay, generic XY plotting, time navigation, non-destructive filter pipelines, table inspection, reusable pipeline recipes, and optional analysis tools.

The current 3D view is a point-cloud renderer with numeric and low-cardinality categorical coloring, optional size mapping, and STL surface overlay with a user-entered scale. Export presets provide reusable field selection and numeric time-window export. CAD assemblies, contact glyph rendering, particle picking, spatial clipping, volume fields, lazy loading, and large-scale GPU rendering are later milestones and must not be represented as complete yet.


## Target application architecture

The detailed five-tab workflow, engineering KPI definitions, Rocky API capability map, data provenance contract, boundary/contact requirements and out-of-core performance design are maintained in [APP_ARCHITECTURE.md](APP_ARCHITECTURE.md). The engineering data collection plan is in [ENGINEERING_DATA_PLAN.md](ENGINEERING_DATA_PLAN.md).
