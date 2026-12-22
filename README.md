# Rocky DEM Advanced — Universal Simulation Post-Processing

Windows desktop environment for exploring, filtering, visualizing, and post-processing one simulation run at a time. The first native data adapter targets Ansys Rocky DEM 2025 R1 SP00; the desktop analysis core is designed to work with general tabular and particle datasets.

The application does not run DEM simulations and does not modify the source Rocky project. Rocky integration is performed by a read-only PrePost bridge that exports results to files.

## Workspace

The UI follows established engineering post-processing patterns from EDEM Analyst, OVITO, ParaView, Tecplot, and EnSight:

- **Project Explorer (left):** loaded datasets and sources.
- **Pipeline (left):** ordered, non-destructive filters and Calculator-derived fields that can be enabled, disabled, removed, saved as a recipe, and reused.
- **Quick command search:** common actions and workspace panels are searchable with Ctrl+K or Ctrl+Space.
- **Export presets:** repeatable column selection and time-window filters, saved and loaded as JSON templates.
- **Workspace sessions:** save/reopen source links, per-dataset Pipelines, active dataset, time selection, selected workspace tab, and panel layout in a portable JSON-based session file.
- **Background import:** several files can be selected at once; CSV and Parquet are read in chunks on a worker thread with progress messages and cancellation. The final dataset is currently materialized in memory; lazy querying is a later milestone.
- **Generic plots:** display multiple numeric fields from the active run against one shared time or coordinate axis.
- **Spatial View (center):** interactive 3D point-cloud viewport with coordinate mapping, numeric/categorical field coloring, point-size mapping, bounded rendering, and semi-transparent STL equipment geometry overlay.
- **Data profiling:** global duplicate/missing-cell rates, memory footprint and per-field summaries including data type, uniqueness, finite values, quantiles and frequent categories.
- **Spatial selections:** reusable box, sphere, finite cylinder, and plane half-space ROIs with JSON presets and selected-row export.
- **Plots (center):** generic XY plots from any numeric fields.
- **Data Inspector (bottom):** table preview for the active time step or filtered dataset.
- **Properties / Information (right):** data types, missing values, numeric range, row count, and source path.
- **Time Controller (bottom):** select the time field explicitly and navigate/play back unique saved values. A conventional time column is preselected only when its name is recognized.
- **Analysis extensions:** built-in tools and third-party Python entry points are hosted separately from the core workspace; tools can declare data prerequisites and report when a dataset is incompatible.
- **Generic numeric distributions:** histogram any numeric field, including negative values, with optional weighting by another numeric field. Particle-size granulometry is kept as a separate DEM-specific extension.
- **Generic time-series analysis:** time-domain statistics and one-sided FFT for any selected numeric field, with explicit time/signal labels and sampling-uniformity checks. The mechanics-focused vibration analysis remains a separate engineering extension.

Panels are dockable. The original source tables are kept unchanged; pipeline operations affect only the current view. Workspace sessions store links to source files/folders (not copies of the data), per-dataset pipelines, and window layout. Source files must remain available at their recorded paths when reopening a session.

## Data import

Supported tabular inputs:
- CSV (chunk-aware read)
- XLSX / XLS
- Parquet (batch-aware read)
- Feather
- Rocky bridge export directory (recursive CSV import plus manifest.json)

Geometry inputs currently include ASCII/binary STL surface meshes, rendered as triangle surfaces and optionally overlaid on point clouds. STL physical units are not encoded and must not be inferred. The 3D renderer reads three numeric coordinate columns and can color points by a numeric or categorical property. It can overlay binary or ASCII STL surface geometry; because STL does not encode reliable physical units, its scale relative to particle coordinates is entered explicitly. Spatial units are never inferred from field names; kinematic, signal, and flow calculations require an explicit unit choice. The current viewport displays particle/point snapshots with an STL surface overlay. CAD assemblies, other mesh formats, interactive particle picking, spatial clipping, and large-scale GPU rendering are future work.

## Pipeline filters and Calculator

The Pipeline supports filters and derived fields calculated from existing columns. The safe Calculator supports arithmetic, comparisons, boolean conditions, membership, and a whitelist of numeric functions (`sqrt`, `abs`, `log`, `sin`, `cos`, `hypot`, `clip`, and others). Arbitrary Python execution, attribute access, imports, and unapproved calls are rejected.

Examples:

    diameter > 0.001 and velocity_x > 0.2
    material in ['Material A', 'Material B']
    col('Coordinate : X') >= 0

Calculator field example:

    speed = sqrt(vx**2 + vy**2)

Power exponents and expression complexity are bounded. Source datasets are never overwritten. Pipeline recipes are stored as JSON and can be reused on another dataset with compatible field names. Export presets independently store selected fields and optional time bounds.

## Rocky DEM 2025 R1 SP00 bridge

Script: rocky_bridge/script_rocky_advanced_export.py.

1. Open a completed Rocky project in Rocky 2025 R1 SP00.
2. Run the script through the Rocky PrePost Scripts panel.
3. Save the Rocky project if it has not been saved yet. The script creates a `Rocky_Advanced_Export` folder next to the active `.rocky` project file.
4. In Rocky DEM Advanced, use **Import Rocky** and select that folder.

The bridge only reads and exports data already saved in Rocky: available curves, Grid Function inventories/arrays, particle snapshots, and any accessible existing process outputs. It does not create or modify User Processes, Trajectory Processes, Eulerian Statistics, solver settings, collection settings, or any object in the Rocky project. New virtual measurement regions, tracking attempts, Eulerian binning, and engineering calculations are performed only in Rocky DEM Advanced. Particle/contact Grid Function array export is opt-in and disabled by default. Values are not converted from Rocky native units.

Important limitations:

- Availability depends on saved results and data collection settings in the source Rocky study.
- particle_index is an index within one snapshot, not a persistent particle ID.
- Stable particle identity is runtime-probed but not guaranteed by the cited API contract. Particle trajectories must not be reconstructed from row order.
- Contact histories are available only when the relevant contact collection was enabled during the calculation.
- Coordinates and time are exported in native model units without conversion. Units must be verified for the source project; a field name alone does not establish a unit. Analysis tools that convert to SI require the user to select the source units explicitly.
- The bridge is strictly read-only: no process creation, property edits, solver changes, or saving back into the Rocky project. If required results were not saved during the original calculation, they cannot be enabled retroactively by this tool.

See docs/ROCKY_API_2025_R1_SP00.md for verified API integration points, docs/PRODUCT_DIRECTION.md for product rationale, and docs/APP_ARCHITECTURE.md for the five-tab engineering post-processing architecture, performance model and implementation stages.

## Installation from source

PowerShell:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    pip install -e .
    python -m rocky_advanced.app

## Automated tests

    python -m pytest -q

## Windows executable

GitHub Actions runs tests and builds RockyDEMAdvanced.exe as the RockyDEMAdvanced-Windows11-x64 artifact. The executable still needs validation on a target Windows 11 system and with real Rocky result files before production use.

## Roadmap

1. **Data adapters:** robust Rocky entities, particle snapshots, contacts, Grid Functions, units and provenance; import from other DEM/CFD/FEA result formats.
2. **Spatial exploration:** CAD assemblies and additional mesh formats, clipping planes, interactive ROI selection, picking, coordinate probing and contact visualization.
3. **Pipeline modifiers:** derived properties, spatial selections, temporal statistics, binning, query groups, reusable export presets, and batch processing.
4. **Visualization:** multi-view layouts, color maps and legends, vector/glyph display, animation export, annotations, and publication-quality plots.
5. **Data scale:** lazy/chunked readers, background workers, progress/cancellation, memory monitoring, and benchmarks on large transient datasets.
6. **Analysis extensions:** contact networks, particle tracking, residence time, mixing/segregation and discipline-specific modules.

The roadmap separates what is already implemented from planned features. No result or property is presented as available until it has been confirmed in the source dataset.


Extension developers: see docs/EXTENSIONS.md for the analysis plugin contract and entry-point registration.