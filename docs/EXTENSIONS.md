# Extension development

Rocky DEM Advanced separates the general workspace from optional discipline-specific analysis. Third-party Python packages can add tools without modifying the host application.

## Analysis tool entry point

A plugin package must expose a factory returning AnalysisToolSpec through the Python entry-point group rocky_advanced.analysis_tools.

Example pyproject.toml:

    [project.entry-points."rocky_advanced.analysis_tools"]
    my_post_tool = "my_post_tool.plugin:tool_spec"

Example my_post_tool/plugin.py:

    import pandas as pd
    from PySide6.QtWidgets import QLabel
    from rocky_advanced.core.plugins import AnalysisToolSpec

    def create_widget(parent):
        return QLabel("My simulation analysis")

    def set_dataset(widget, frame: pd.DataFrame | None):
        if frame is None:
            widget.setText("No dataset loaded")
        else:
            widget.setText(
                f"Loaded {len(frame)} rows and {len(frame.columns)} fields"
            )

    def available(frame):
        if frame is None:
            return False, "Load a dataset first."
        if not len(frame.select_dtypes(include="number").columns):
            return False, "At least one numeric field is required."
        return True, "Numeric data is available."

    def tool_spec():
        return AnalysisToolSpec(
            plugin_id="my-post-tool",
            title="My analysis",
            description="A plugin example.",
            category="General",
            create_widget=create_widget,
            set_dataset=set_dataset,
            availability=available,
        )

## Plugin contract

- plugin_id: stable unique identifier, lowercase letters/digits plus ., _ or -.
- title and description: user-visible tab label and help text.
- category: a display/grouping hint such as General, DEM, CFD, or FEA.
- create_widget(parent): creates the Qt widget used by the tool.
- set_dataset(widget, frame): supplies the currently active filtered dataset, or None.
- availability(frame): optional callback returning (is_available, reason) or a boolean. The host disables the tab when required data is absent.

The host does not assume physical units, particle identity, cell topology, or field meaning. A tool must request or validate those explicitly and must document any assumptions and derived quantities.

## Safety and compatibility

Entry points are Python code. Installing a third-party plugin grants it the same local-user privileges as the application, so install only trusted packages.

The extension API is currently versioned with the package release and is not yet a stable external ABI. Keep plugin dependencies isolated and validate against the installed Rocky DEM Advanced version.

## Planned source adapters

A separate adapter registry is planned for non-tabular simulation formats and solver-specific APIs. It will describe source capabilities (point data, cell data, mesh, time series, contacts, units) before loading. A source adapter must never silently invent missing fields or units.
