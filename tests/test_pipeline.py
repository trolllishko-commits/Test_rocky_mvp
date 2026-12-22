import pandas as pd
import pytest

from rocky_advanced.core.pipeline import DataPipeline, FilterExpressionError, filter_frame


def sample_frame():
    return pd.DataFrame({
        "diameter": [0.1, 0.3, 0.5, 0.7],
        "velocity_x": [0.0, 0.2, 0.4, 0.8],
        "material": ["Steel", "Steel", "Aluminium", "Steel"],
        "Coordinate : X": [-1.0, 0.0, 1.0, 2.0],
    })


def test_filter_combines_numeric_and_boolean_conditions():
    result = filter_frame(sample_frame(), "diameter > 0.2 and velocity_x >= 0.4")
    assert result.index.tolist() == [2, 3]


def test_filter_supports_exact_column_names_with_spaces():
    result = filter_frame(sample_frame(), "col('Coordinate : X') >= 1")
    assert result.index.tolist() == [2, 3]


def test_filter_supports_membership():
    result = filter_frame(sample_frame(), "material in ['Steel']")
    assert result.index.tolist() == [0, 1, 3]


@pytest.mark.parametrize("expression", [
    "__import__('os').system('whoami')",
    "diameter.__class__",
    "diameter[0]",
    "[x for x in diameter]",
    "open('secret')",
])
def test_filter_rejects_python_execution_and_attribute_access(expression):
    with pytest.raises(FilterExpressionError):
        filter_frame(sample_frame(), expression)


def test_pipeline_is_non_destructive_and_serializable():
    frame = sample_frame()
    pipeline = DataPipeline()
    pipeline.add_filter("diameter >= 0.3")
    result = pipeline.apply(frame)
    assert len(result) == 3
    assert len(frame) == 4

    restored = DataPipeline.from_dict(pipeline.to_dict())
    assert restored.apply(frame).equals(result)


def test_disabled_pipeline_step_is_ignored():
    pipeline = DataPipeline()
    step = pipeline.add_filter("diameter >= 0.3")
    step.enabled = False
    assert len(pipeline.apply(sample_frame())) == 4
