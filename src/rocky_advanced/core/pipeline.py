"""Safe, non-destructive data filters and calculator steps."""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from functools import reduce
from operator import and_, or_
from typing import Any

import numpy as np
import pandas as pd


_ALLOWED_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda base, exponent: _safe_power(base, exponent),
}
_ALLOWED_COMPARE = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}


def _numeric_operand(value: Any) -> bool:
    if isinstance(value, pd.Series):
        return pd.api.types.is_numeric_dtype(value.dtype) and not pd.api.types.is_bool_dtype(value.dtype)
    if np.isscalar(value):
        return isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))
    return isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number)


def _safe_power(base: Any, exponent: Any) -> Any:
    if not _numeric_operand(base) or not _numeric_operand(exponent):
        raise FilterExpressionError("Power operation requires numeric operands")
    exponent_values = np.asarray(exponent, dtype=float)
    finite_exponents = exponent_values[np.isfinite(exponent_values)]
    if np.isinf(exponent_values).any() or np.any(np.abs(finite_exponents) > 16):
        raise FilterExpressionError("Power exponent must be finite and within ±16")
    return base ** exponent


_ALLOWED_FUNCTIONS = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "log": np.log,
    "log10": np.log10,
    "exp": np.exp,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "atan2": np.arctan2,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "hypot": np.hypot,
    "clip": np.clip,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
    "degrees": np.degrees,
    "radians": np.radians,
    "isfinite": np.isfinite,
    "isnan": np.isnan,
}


class FilterExpressionError(ValueError):
    """Raised when a user expression is syntactically or semantically invalid."""


def _as_mask(value: Any, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        if not value.index.equals(index):
            raise FilterExpressionError("Filter expression produced a misaligned series")
        return value.fillna(False).astype(bool)
    if np.isscalar(value):
        return pd.Series(bool(value), index=index)
    array = np.asarray(value)
    if array.ndim == 1 and len(array) == len(index):
        return pd.Series(array, index=index).fillna(False).astype(bool)
    raise FilterExpressionError("Filter expression must produce a boolean condition")


def _evaluate(node: ast.AST, frame: pd.DataFrame) -> Any:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, frame)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float, bool)) or node.value is None:
            return node.value
        raise FilterExpressionError("Unsupported literal value")
    if isinstance(node, ast.Name):
        if node.id in frame.columns:
            return frame[node.id]
        if node.id == "pi":
            return float(np.pi)
        if node.id == "e":
            return float(np.e)
        raise FilterExpressionError(f"Unknown column or constant: {node.id}")
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [_evaluate(item, frame) for item in node.elts]
        if not all(np.isscalar(item) for item in values):
            raise FilterExpressionError("Lists may contain only literal values")
        return values
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise FilterExpressionError("Only approved mathematical functions are allowed")
        if node.func.id == "col":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
                raise FilterExpressionError("Use col('exact column name')")
            column = node.args[0].value
            if not isinstance(column, str) or column not in frame.columns:
                raise FilterExpressionError(f"Unknown column: {column}")
            return frame[column]
        function = _ALLOWED_FUNCTIONS.get(node.func.id)
        if function is None:
            raise FilterExpressionError(f"Function is not allowed: {node.func.id}")
        arguments = [_evaluate(argument, frame) for argument in node.args]
        if not all(_numeric_operand(argument) for argument in arguments):
            raise FilterExpressionError(f"{node.func.id}() requires numeric arguments")
        try:
            return function(*arguments)
        except Exception as exc:
            raise FilterExpressionError(
                f"Could not evaluate {node.func.id}(): {exc}"
            ) from exc
    if isinstance(node, ast.BinOp):
        operation = _ALLOWED_BINARY.get(type(node.op))
        if operation is None:
            raise FilterExpressionError("Unsupported arithmetic operation")
        left = _evaluate(node.left, frame)
        right = _evaluate(node.right, frame)
        if not _numeric_operand(left) or not _numeric_operand(right):
            raise FilterExpressionError("Arithmetic operations require numeric operands")
        return operation(left, right)
    if isinstance(node, ast.UnaryOp):
        value = _evaluate(node.operand, frame)
        if isinstance(node.op, ast.Not):
            return ~_as_mask(value, frame.index)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return +value
        raise FilterExpressionError("Unsupported unary operation")
    if isinstance(node, ast.BoolOp):
        operation = and_ if isinstance(node.op, ast.And) else or_ if isinstance(node.op, ast.Or) else None
        if operation is None:
            raise FilterExpressionError("Unsupported boolean operation")
        values = [_as_mask(_evaluate(value, frame), frame.index) for value in node.values]
        return reduce(operation, values)
    if isinstance(node, ast.Compare):
        left = _evaluate(node.left, frame)
        results = []
        for operation_node, comparator in zip(node.ops, node.comparators):
            right = _evaluate(comparator, frame)
            operation = _ALLOWED_COMPARE.get(type(operation_node))
            if operation is not None:
                result = operation(left, right)
            elif isinstance(operation_node, (ast.In, ast.NotIn)):
                if not isinstance(right, (list, tuple, set)):
                    raise FilterExpressionError("Right side of 'in' must be a list of literals")
                result = left.isin(right) if isinstance(left, pd.Series) else left in right
                if isinstance(operation_node, ast.NotIn):
                    result = ~result if isinstance(result, pd.Series) else not result
            else:
                raise FilterExpressionError("Unsupported comparison operation")
            results.append(_as_mask(result, frame.index))
            left = right
        return reduce(and_, results)
    raise FilterExpressionError(f"Unsupported expression element: {type(node).__name__}")


def evaluate_expression(frame: pd.DataFrame, expression: str) -> pd.Series:
    """Evaluate an approved expression into a new column aligned to frame rows.

    Examples:
        sqrt(velocity_x**2 + velocity_y**2)
        abs(col('Coordinate : X'))
        maximum(temperature - 273.15, 0)
    """
    if not expression or not expression.strip():
        raise FilterExpressionError("Expression cannot be empty")
    if len(expression) > 2000:
        raise FilterExpressionError("Expression is too long (maximum 2,000 characters)")
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 200:
            raise FilterExpressionError("Expression is too complex (maximum 200 syntax nodes)")
        value = _evaluate(tree, frame)
        if isinstance(value, pd.Series):
            if not value.index.equals(frame.index):
                raise FilterExpressionError("Calculated field is not aligned with the source table")
            return value.copy()
        if np.isscalar(value):
            return pd.Series(value, index=frame.index)
        array = np.asarray(value)
        if array.ndim != 1 or len(array) != len(frame):
            raise FilterExpressionError("Calculated field must return one value per source row")
        return pd.Series(array, index=frame.index)
    except FilterExpressionError:
        raise
    except Exception as exc:
        raise FilterExpressionError(str(exc)) from exc


def filter_frame(frame: pd.DataFrame, expression: str) -> pd.DataFrame:
    """Return a filtered copy using a restricted expression language.

    Examples:
        diameter > 0.001 and velocity_x > 0.2
        col('Coordinate : X') >= 0
        material in ['Steel', 'Aluminium']
        isfinite(speed) and speed < 10

    Python calls outside the approved math list, attribute access, indexing,
    imports, and comprehensions are rejected.
    """
    if not expression or not expression.strip():
        return frame.copy()
    if len(expression) > 2000:
        raise FilterExpressionError("Expression is too long (maximum 2,000 characters)")
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 200:
            raise FilterExpressionError("Expression is too complex (maximum 200 syntax nodes)")
        mask = _as_mask(_evaluate(tree, frame), frame.index)
        return frame.loc[mask].copy()
    except FilterExpressionError:
        raise
    except Exception as exc:
        raise FilterExpressionError(str(exc)) from exc


@dataclass
class PipelineStep:
    operation: str
    expression: str
    enabled: bool = True
    label: str = ""
    output_name: str | None = None

    def __post_init__(self) -> None:
        if self.operation not in {"filter", "derive"}:
            raise ValueError(f"Unsupported pipeline operation: {self.operation}")
        if not self.expression.strip():
            raise ValueError("Pipeline expression cannot be empty")
        if self.operation == "derive" and not (self.output_name or "").strip():
            raise ValueError("Derived fields require an output name")
        if not self.label:
            self.label = (
                f"{self.output_name} = {self.expression}"
                if self.operation == "derive"
                else self.expression
            )


class DataPipeline:
    """Serializable, non-destructive sequence of filters and derived fields."""

    def __init__(self, steps: list[PipelineStep] | None = None):
        self.steps = list(steps or [])

    def add_filter(self, expression: str, label: str = "") -> PipelineStep:
        step = PipelineStep("filter", expression, True, label)
        self.steps.append(step)
        return step

    def add_derived_field(
        self, output_name: str, expression: str, label: str = ""
    ) -> PipelineStep:
        step = PipelineStep(
            "derive", expression, True, label, output_name=output_name
        )
        self.steps.append(step)
        return step

    def remove_step(self, index: int) -> None:
        del self.steps[index]

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        for step in self.steps:
            if not step.enabled:
                continue
            if step.operation == "filter":
                result = filter_frame(result, step.expression)
            elif step.operation == "derive":
                if step.output_name in result.columns:
                    raise FilterExpressionError(
                        f"Derived field already exists: {step.output_name}"
                    )
                result[step.output_name] = evaluate_expression(
                    result, step.expression
                )
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"steps": [asdict(step) for step in self.steps]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataPipeline":
        return cls([PipelineStep(**item) for item in data.get("steps", [])])
