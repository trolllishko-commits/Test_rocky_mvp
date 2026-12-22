import pandas as pd
import pytest

from rocky_advanced.core.plugins import (
    AnalysisToolRegistry,
    AnalysisToolSpec,
    PluginRegistrationError,
    has_numeric_fields,
)


def make_spec(plugin_id="sample-tool"):
    return AnalysisToolSpec(
        plugin_id=plugin_id,
        title="Sample tool",
        description="A test analysis extension.",
        create_widget=lambda parent: object(),
        set_dataset=lambda widget, frame: None,
        availability=lambda frame: has_numeric_fields(frame, 1),
    )


def test_registry_preserves_registration_order_and_lookup():
    registry = AnalysisToolRegistry()
    first = make_spec("first-tool")
    second = make_spec("second-tool")
    registry.register(first)
    registry.register(second)
    assert registry.tools() == (first, second)
    assert registry.get("first-tool") is first


def test_registry_rejects_duplicate_or_invalid_plugin_ids():
    registry = AnalysisToolRegistry()
    registry.register(make_spec())
    with pytest.raises(PluginRegistrationError, match="Duplicate"):
        registry.register(make_spec())
    with pytest.raises(PluginRegistrationError, match="Plugin ID"):
        registry.register(make_spec("Not Valid"))


def test_registry_checks_data_requirements_without_assuming_field_names():
    registry = AnalysisToolRegistry()
    spec = make_spec()
    registry.register(spec)
    assert registry.availability(spec, None)[0] is False
    assert registry.availability(spec, pd.DataFrame({"temperature": [1.0]}))[0] is True
    assert registry.availability(spec, pd.DataFrame({"material": ["steel"]}))[0] is False


def test_registry_handles_plugin_availability_errors():
    registry = AnalysisToolRegistry()
    spec = AnalysisToolSpec(
        plugin_id="broken-tool",
        title="Broken",
        description="Always raises an error.",
        create_widget=lambda parent: object(),
        set_dataset=lambda widget, frame: None,
        availability=lambda frame: 1 / 0,
    )
    registry.register(spec)
    available, message = registry.availability(spec, pd.DataFrame())
    assert available is False
    assert "Availability check failed" in message


def test_registry_discovers_external_entry_points(monkeypatch):
    spec = make_spec("external-tool")

    class FakeEntryPoint:
        name = "external"

        def load(self):
            return lambda: spec

    monkeypatch.setattr(
        "rocky_advanced.core.plugins.entry_points",
        lambda: {"rocky_advanced.analysis_tools": [FakeEntryPoint()]},
    )
    registry = AnalysisToolRegistry()
    loaded = registry.discover_entry_points()
    assert loaded == ["external-tool"]
    assert registry.get("external-tool") is spec


def test_registry_isolates_failed_external_plugins(monkeypatch):
    class BrokenEntryPoint:
        name = "broken"

        def load(self):
            raise RuntimeError("load error")

    monkeypatch.setattr(
        "rocky_advanced.core.plugins.entry_points",
        lambda: {"rocky_advanced.analysis_tools": [BrokenEntryPoint()]},
    )
    registry = AnalysisToolRegistry()
    assert registry.discover_entry_points() == []
    assert registry.discovery_errors
    assert "load error" in registry.discovery_errors[0]


def test_tools_without_availability_callback_are_enabled():
    registry = AnalysisToolRegistry()
    spec = AnalysisToolSpec(
        plugin_id="always-available",
        title="Always",
        description="No input restrictions.",
        create_widget=lambda parent: object(),
        set_dataset=lambda widget, frame: None,
    )
    registry.register(spec)
    assert registry.availability(spec, None) == (True, "")



def test_builtin_registry_separates_generic_distribution_from_dem_granulometry():
    from rocky_advanced.ui.analysis_tools_page import _register_builtin_tools

    registry = AnalysisToolRegistry()
    _register_builtin_tools(registry)
    generic = registry.get("numeric-distribution")
    dem = registry.get("particle-size-distribution")
    assert generic.category == "General"
    assert dem.category == "Rocky DEM"
    assert "любого числового поля" in generic.description
    assert "размеров частиц" in dem.description



def test_builtin_registry_separates_generic_time_series_from_vibration_analysis():
    from rocky_advanced.ui.analysis_tools_page import _register_builtin_tools

    registry = AnalysisToolRegistry()
    _register_builtin_tools(registry)
    generic = registry.get("time-series-analysis")
    vibration = registry.get("vibration-analysis")
    assert generic.category == "General"
    assert vibration.category == "Engineering"
    assert "любого числового поля" in generic.description
    assert "единиц" in vibration.description
