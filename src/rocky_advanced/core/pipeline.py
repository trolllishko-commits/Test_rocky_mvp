"""Safe, non-destructive data filtering and pipeline steps."""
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
    ast.Mod: lambda a, b: a % b,
}
_ALLOWED_COMPARE = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}


class FilterExpressionError(ValueError):
    """Raised when a user filter is syntactically or semantically invalid."""


def _as_mask(value: Any, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        if not value.index.equals(index):
            raise FilterExpressionError("Filter expression produced a misaligned series")
        return value.fillna(False).astype(bool)
    if np.isscalar(value):
        return pd.Series(bool(value), index=index)
    raise FilterExpressionError("Filter expression must produce a boolean condition")


def _evaluate(node: ast.AST, frame: pd.DataFrame) -> Any:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, frame)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float, bool)) or node.value is None:
            return node.value
        raise FilterExpressionError("Unsupported literal value")
    if isinstance(node, ast.Name):
        if node.id not in frame.columns:
            raise FilterExpressionError(f"Unknown column: {node.id}")
        return frame[node.id]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [_evaluate(item, frame) for item in node.elts]
        if not all(np.isscalar(item) for item in values):
            raise FilterExpressionError("Lists may contain only literal values")
        return values
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id != "col":
            raise FilterExpressionError("Only col('column name') is allowed as a function")
        if node.keywords or len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
            raise FilterExpressionError("Use col('exact column name')")
        column = node.args[0].value
        if not isinstance(column, str) or column not in frame.columns:
            raise FilterExpressionError(f"Unknown column: {column}")
        return frame[column]
    if isinstance(node, ast.BinOp):
        operation = _ALLOWED_BINARY.get(type(node.op))
        if operation is None:
            raise FilterExpressionError("Unsupported arithmetic operation")
        return operation(_evaluate(node.left, frame), _evaluate(node.right, frame))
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


def filter_frame(frame: pd.DataFrame, expression: str) -> pd.DataFrame:
    """Return a filtered copy using a restricted expression language.

    Examples:
        diameter > 0.001 and velocity_x > 0.2
        col('Coordinate : X') >= 0
        material in ['Steel', 'Aluminium']
    Python calls, attribute access, indexing, imports, and comprehensions are rejected.
    """
    if not expression or not expression.strip():
        return frame.copy()
    try:
        tree = ast.parse(expression, mode="eval")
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

    def __post_init__(self) -> None:
        if self.operation != "filter":
            raise ValueError(f"Unsupported pipeline operation: {self.operation}")
        if not self.expression.strip():
            raise ValueError("Pipeline expression cannot be empty")
        if not self.label:
            self.label = self.expression


class DataPipeline:
    """Small serializable non-destructive pipeline, initially supporting filters."""

    def __init__(self, steps: list[PipelineStep] | None = None):
        self.steps = list(steps or [])

    def add_filter(self, expression: str, label: str = "") -> PipelineStep:
        step = PipelineStep("filter", expression, True, label)
        self.steps.append(step)
        return step

    def remove_step(self, index: int) -> None:
        del self.steps[index]

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        for step in self.steps:
            if step.enabled and step.operation == "filter":
                result = filter_frame(result, step.expression)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"steps": [asdict(step) for step in self.steps]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataPipeline":
        return cls([PipelineStep(**item) for item in data.get("steps", [])])
