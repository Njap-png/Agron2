"""Truth-table generation and logical property checks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Mapping

from core.algorithms.symbolic_reasoning.expressions import LogicExpression


@dataclass(frozen=True)
class TruthTableRow:
    """One immutable truth-table row."""

    assignment: Mapping[str, bool]
    result: bool


def _validate_expression(expression: LogicExpression) -> None:
    if not isinstance(expression, LogicExpression):
        raise TypeError("expression must be a LogicExpression.")


def _validate_limit(max_variables: int) -> None:
    if (
        isinstance(max_variables, bool)
        or not isinstance(max_variables, int)
        or max_variables < 0
    ):
        raise ValueError("max_variables must be a non-negative integer.")


def truth_table(
    expression: LogicExpression,
    max_variables: int = 16,
) -> list[TruthTableRow]:
    """
    Generate every possible truth assignment and its expression result.

    Variables are sorted alphabetically for deterministic output.
    A limit prevents accidentally generating excessively large tables.
    """
    _validate_expression(expression)
    _validate_limit(max_variables)

    variables = sorted(expression.variables())

    if len(variables) > max_variables:
        raise ValueError(
            f"Expression contains {len(variables)} variables; "
            f"the configured limit is {max_variables}."
        )

    rows = []

    for values in product((False, True), repeat=len(variables)):
        assignment = dict(zip(variables, values))

        rows.append(
            TruthTableRow(
                assignment=MappingProxyType(assignment),
                result=expression.evaluate(assignment),
            )
        )

    return rows


def is_satisfiable(
    expression: LogicExpression,
    max_variables: int = 16,
) -> bool:
    """Return True if at least one assignment makes the expression true."""
    return any(
        row.result for row in truth_table(expression, max_variables)
    )


def is_valid(
    expression: LogicExpression,
    max_variables: int = 16,
) -> bool:
    """Return True if every possible assignment makes the expression true."""
    return all(
        row.result for row in truth_table(expression, max_variables)
    )


def is_contradiction(
    expression: LogicExpression,
    max_variables: int = 16,
) -> bool:
    """Return True if no possible assignment makes the expression true."""
    return not is_satisfiable(expression, max_variables)
