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



def test_calculator_expression_creates_derived_field_and_filter_uses_it():
    frame = pd.DataFrame({
        "vx": [3.0, 0.0, 6.0],
        "vy": [4.0, 2.0, 8.0],
    })
    pipeline = DataPipeline()
    pipeline.add_derived_field("speed", "sqrt(vx**2 + vy**2)")
    pipeline.add_filter("speed >= 5")
    result = pipeline.apply(frame)
    assert result["speed"].tolist() == pytest.approx([5.0, 10.0])
    assert result.index.tolist() == [0, 2]
    assert "speed" not in frame.columns


def test_calculator_supports_exact_column_names_and_abs():
    frame = pd.DataFrame({"Coordinate : X": [-2.0, 3.0]})
    pipeline = DataPipeline()
    pipeline.add_derived_field("absolute_x", "abs(col('Coordinate : X'))")
    assert pipeline.apply(frame)["absolute_x"].tolist() == [2.0, 3.0]


def test_calculator_rejects_unapproved_functions():
    frame = sample_frame()
    pipeline = DataPipeline()
    pipeline.add_derived_field("unsafe", "__import__('os').system('whoami')")
    with pytest.raises(FilterExpressionError):
        pipeline.apply(frame)


def test_calculator_rejects_overwriting_source_field():
    frame = sample_frame()
    pipeline = DataPipeline()
    pipeline.add_derived_field("diameter", "diameter * 2")
    with pytest.raises(FilterExpressionError, match="already exists"):
        pipeline.apply(frame)


def test_pipeline_recipe_roundtrip_preserves_calculated_fields():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    pipeline = DataPipeline()
    pipeline.add_derived_field("double_x", "x * 2")
    restored = DataPipeline.from_dict(pipeline.to_dict())
    assert restored.apply(frame)["double_x"].tolist() == [2.0, 4.0, 6.0]



def test_calculator_rejects_text_arithmetic():
    frame = pd.DataFrame({"material": ["Steel", "Aluminium"]})
    pipeline = DataPipeline()
    pipeline.add_derived_field("bad", "material * 1000000")
    with pytest.raises(FilterExpressionError, match="numeric operands"):
        pipeline.apply(frame)


def test_calculator_limits_power_exponent():
    frame = pd.DataFrame({"x": [2.0, 3.0]})
    pipeline = DataPipeline()
    pipeline.add_derived_field("bad", "x ** 1000")
    with pytest.raises(FilterExpressionError, match="within ±16"):
        pipeline.apply(frame)


def test_calculator_limits_expression_complexity():
    frame = pd.DataFrame({"x": [1.0]})
    pipeline = DataPipeline()
    pipeline.add_derived_field("bad", " + ".join(["x"] * 250))
    with pytest.raises(FilterExpressionError, match="too complex"):
        pipeline.apply(frame)
