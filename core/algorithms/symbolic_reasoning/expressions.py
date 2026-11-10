"""Immutable expression types for propositional logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


class LogicExpression:
    """Base class for propositional logic expressions."""

    def evaluate(self, assignment: Mapping[str, bool]) -> bool:
        """Evaluate this expression under a truth assignment."""
        raise NotImplementedError

    def variables(self) -> frozenset[str]:
        """Return the variable names used by this expression."""
        raise NotImplementedError

    def __and__(self, other: LogicExpression) -> LogicExpression:
        return And(self, _require_expression(other))

    def __or__(self, other: LogicExpression) -> LogicExpression:
        return Or(self, _require_expression(other))

    def __invert__(self) -> LogicExpression:
        return Not(self)

    def implies(self, other: LogicExpression) -> LogicExpression:
        return Implies(self, _require_expression(other))

    def iff(self, other: LogicExpression) -> LogicExpression:
        return Equivalent(self, _require_expression(other))


def _require_expression(value: object) -> LogicExpression:
    if not isinstance(value, LogicExpression):
        raise TypeError("Operands must be LogicExpression instances.")
    return value


def _validate_assignment(
    assignment: Mapping[str, bool],
    required_variables: frozenset[str],
) -> None:
    if not isinstance(assignment, Mapping):
        raise TypeError("assignment must be a mapping of variable names to booleans.")

    for name, value in assignment.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Assignment variable names must be non-empty strings.")
        if not isinstance(value, bool):
            raise TypeError(f"Assignment for '{name}' must be a boolean.")

    missing = required_variables.difference(assignment)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"Missing truth assignments for: {names}")


@dataclass(frozen=True)
class Variable(LogicExpression):
    """A named propositional variable."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Variable name must be a non-empty string.")

    def evaluate(self, assignment: Mapping[str, bool]) -> bool:
        _validate_assignment(assignment, frozenset({self.name}))
        return assignment[self.name]

    def variables(self) -> frozenset[str]:
        return frozenset({self.name})

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Constant(LogicExpression):
    """A logical truth constant."""

    value: bool

    def __post_init__(self) -> None:
        if not isinstance(self.value, bool):
            raise TypeError("Constant value must be a boolean.")

    def evaluate(self, assignment: Mapping[str, bool]) -> bool:
        _validate_assignment(assignment, frozenset())
        return self.value

    def variables(self) -> frozenset[str]:
        return frozenset()

    def __str__(self) -> str:
        return "True" if self.value else "False"


@dataclass(frozen=True)
class Not(LogicExpression):
    """Logical negation."""

    operand: LogicExpression

    def __post_init__(self) -> None:
        _require_expression(self.operand)

    def evaluate(self, assignment: Mapping[str, bool]) -> bool:
        _validate_assignment(assignment, self.variables())
        return not self.operand.evaluate(assignment)

    def variables(self) -> frozenset[str]:
        return self.operand.variables()

    def __str__(self) -> str:
        return f"~({self.operand})"


@dataclass(frozen=True)
class And(LogicExpression):
    """Logical conjunction."""

    left: LogicExpression
    right: LogicExpression

    def __post_init__(self) -> None:
        _require_expression(self.left)
        _require_expression(self.right)

    def evaluate(self, assignment: Mapping[str, bool]) -> bool:
        _validate_assignment(assignment, self.variables())
        return self.left.evaluate(assignment) and self.right.evaluate(assignment)

    def variables(self) -> frozenset[str]:
        return self.left.variables() | self.right.variables()

    def __str__(self) -> str:
        return f"({self.left} & {self.right})"


@dataclass(frozen=True)
class Or(LogicExpression):
    """Logical disjunction."""

    left: LogicExpression
    right: LogicExpression

    def __post_init__(self) -> None:
        _require_expression(self.left)
        _require_expression(self.right)

    def evaluate(self, assignment: Mapping[str, bool]) -> bool:
        _validate_assignment(assignment, self.variables())
        return self.left.evaluate(assignment) or self.right.evaluate(assignment)

    def variables(self) -> frozenset[str]:
        return self.left.variables() | self.right.variables()

    def __str__(self) -> str:
        return f"({self.left} | {self.right})"


@dataclass(frozen=True)
class Implies(LogicExpression):
    """Logical implication."""

    left: LogicExpression
    right: LogicExpression

    def __post_init__(self) -> None:
        _require_expression(self.left)
        _require_expression(self.right)

    def evaluate(self, assignment: Mapping[str, bool]) -> bool:
        _validate_assignment(assignment, self.variables())
        return (not self.left.evaluate(assignment)) or self.right.evaluate(assignment)

    def variables(self) -> frozenset[str]:
        return self.left.variables() | self.right.variables()

    def __str__(self) -> str:
        return f"({self.left} -> {self.right})"


@dataclass(frozen=True)
class Equivalent(LogicExpression):
    """Logical equivalence."""

    left: LogicExpression
    right: LogicExpression

    def __post_init__(self) -> None:
        _require_expression(self.left)
        _require_expression(self.right)

    def evaluate(self, assignment: Mapping[str, bool]) -> bool:
        _validate_assignment(assignment, self.variables())
        return self.left.evaluate(assignment) == self.right.evaluate(assignment)

    def variables(self) -> frozenset[str]:
        return self.left.variables() | self.right.variables()

    def __str__(self) -> str:
        return f"({self.left} <-> {self.right})"


TRUE = Constant(True)
FALSE = Constant(False)
