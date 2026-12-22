# Rocky DEM Advanced — Universal Simulation Post-Processing

Windows desktop environment for exploring, filtering, visualizing, and post-processing one simulation run at a time. The first native data adapter targets Ansys Rocky DEM 2025 R1 SP00; the desktop analysis core is designed to work with general tabular and particle datasets.

The application does not run DEM simulations and does not modify the source Rocky project. Rocky integration is performed by a read-only PrePost bridge that exports results to files.

## Workspace

The central workspace is organized into five persistent engineering areas:

1. **Dashboard / Overview:** dataset health, row count, distinct particle IDs and time-step range when the corresponding fields are present; a Particles Count curve is shown only when a particle identifier and time field are available. Missing metadata is reported as unavailable rather than replaced with assumed values.
2. **Particle Analysis:** 3D point-cloud view with numeric/categorical coloring and point-size mapping, ID-based trajectory/kinematics analysis, generic distributions, particle-size distributions, and reusable spatial selections.
3. **Contacts & Forces:** statistics for exported contact snapshots, including coordination numbers and histograms for available normal/tangential force and overlap fields. Spatial contact-network rendering and Force Chains are not implemented yet; they require validated contact-pair identifiers, contact positions and vector forces.
4. **Boundary Interaction:** a first boundary-contact summary grouped by an explicit wall/boundary identifier, with mean and maximum force when suitable exported fields exist. Surface heatmaps, validated wear reconstruction, impulses and integrated force/moment histories remain planned and require face mapping, geometry, time-resolved force vectors and application points.
5. **Statistics & Plots:** multi-curve XY plots, plane-crossing mass-flow and residence-time analysis, time-series statistics/FFT, vibration analysis, and third-party extensions. The current virtual measurement tool supports control planes; arbitrary virtual volumes and Eulerian grid averaging are further development stages.

The Project Explorer, non-destructive Pipeline, contextual Properties, Data Inspector, and Time Controller remain available alongside the five tabs. Pipeline recipes, export presets and workspace sessions are reusable. Source tables are not modified by analysis.

## Performance and data scale

CSV and Parquet imports are chunk-aware and cancellable, but the resulting DataFrame is currently materialized in memory. The 3D point-cloud renderer bounds the number of displayed points; this visual limit does not reduce the data used by numeric analysis. Lazy/out-of-core access across millions of particles and very long transient histories is not yet complete and must be benchmarked before production-scale claims.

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