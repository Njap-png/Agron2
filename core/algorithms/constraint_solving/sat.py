from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from core.algorithms.symbolic_reasoning.expressions import (
    And,
    Constant,
    Equivalent,
    Implies,
    LogicExpression,
    Not,
    Or,
    Variable,
)


@dataclass(frozen=True)
class SATResult:
    """Immutable result returned by the SAT solver."""

    status: str
    assignment: Mapping[str, bool] | None
    explored_nodes: int
    limit_reached: bool = False

    def __post_init__(self) -> None:
        if self.status not in {"satisfiable", "unsatisfiable", "unknown"}:
            raise ValueError("Invalid SAT result status.")

        if isinstance(self.explored_nodes, bool) or not isinstance(
            self.explored_nodes, int
        ):
            raise TypeError("explored_nodes must be an integer.")

        if self.explored_nodes < 0:
            raise ValueError("explored_nodes cannot be negative.")

        if not isinstance(self.limit_reached, bool):
            raise TypeError("limit_reached must be a boolean.")

        if self.status == "satisfiable":
            if not isinstance(self.assignment, Mapping):
                raise ValueError("A satisfiable result requires an assignment.")

            if self.limit_reached:
                raise ValueError("A successful result cannot reach the node limit.")

            normalized = dict(self.assignment)

            for name, value in normalized.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Assignment names must be non-empty strings.")
                if not isinstance(value, bool):
                    raise TypeError("SAT assignment values must be booleans.")

            object.__setattr__(
                self,
                "assignment",
                MappingProxyType(normalized),
            )
        else:
            if self.assignment is not None:
                raise ValueError(
                    "An unsuccessful or unknown result cannot contain an assignment."
                )

        if self.status == "unknown" and not self.limit_reached:
            raise ValueError("An unknown result must indicate that the limit was reached.")

        if self.status == "unsatisfiable" and self.limit_reached:
            raise ValueError(
                "An unsatisfiable result cannot have an unresolved search limit."
            )

    @property
    def satisfiable(self) -> bool | None:
        """Return True, False, or None when the result is inconclusive."""

        if self.status == "satisfiable":
            return True
        if self.status == "unsatisfiable":
            return False
        return None


class _TseitinEncoder:
    """Convert propositional expressions into an equivalent CNF encoding."""

    def __init__(self) -> None:
        self.clauses: list[tuple[int, ...]] = []
        self.variable_ids: dict[str, int] = {}
        self.next_id = 1

    def new_variable(self) -> int:
        result = self.next_id
        self.next_id += 1
        return result

    def encode(self, expression: LogicExpression) -> int:
        if isinstance(expression, Variable):
            if expression.name not in self.variable_ids:
                self.variable_ids[expression.name] = self.new_variable()
            return self.variable_ids[expression.name]

        if isinstance(expression, Constant):
            result = self.new_variable()
            self.clauses.append((result if expression.value else -result,))
            return result

        if isinstance(expression, Not):
            return -self.encode(expression.operand)

        if isinstance(expression, (And, Or, Implies, Equivalent)):
            left = self.encode(expression.left)
            right = self.encode(expression.right)
            result = self.new_variable()

            if isinstance(expression, And):
                self.clauses.extend(
                    (
                        (-result, left),
                        (-result, right),
                        (result, -left, -right),
                    )
                )
            elif isinstance(expression, Or):
                self.clauses.extend(
                    (
                        (result, -left),
                        (result, -right),
                        (-result, left, right),
                    )
                )
            elif isinstance(expression, Implies):
                # result <-> (not left or right)
                self.clauses.extend(
                    (
                        (result, left),
                        (result, -right),
                        (-result, -left, right),
                    )
                )
            else:
                # result <-> (left == right)
                self.clauses.extend(
                    (
                        (left, right, result),
                        (left, -right, -result),
                        (-left, right, -result),
                        (-left, -right, result),
                    )
                )

            return result

        raise TypeError(
            f"Unsupported logic expression type: {type(expression).__name__}"
        )

    def build(self, expression: LogicExpression) -> list[tuple[int, ...]]:
        root = self.encode(expression)
        self.clauses.append((root,))
        return self.clauses


def _unit_propagate(
    clauses: list[tuple[int, ...]],
    assignment: dict[int, bool],
) -> bool:
    """Apply unit clauses until no more assignments can be inferred."""

    changed = True

    while changed:
        changed = False

        for clause in clauses:
            unassigned: list[int] = []
            satisfied = False

            for literal in clause:
                variable = abs(literal)

                if variable not in assignment:
                    unassigned.append(literal)
                elif assignment[variable] == (literal > 0):
                    satisfied = True
                    break

            if satisfied:
                continue

            if not unassigned:
                return False

            if len(unassigned) == 1:
                literal = unassigned[0]
                variable = abs(literal)
                value = literal > 0

                if variable in assignment:
                    if assignment[variable] != value:
                        return False
                else:
                    assignment[variable] = value
                    changed = True

    return True


def _all_clauses_satisfied(
    clauses: list[tuple[int, ...]],
    assignment: Mapping[int, bool],
) -> bool:
    for clause in clauses:
        if not any(
            abs(literal) in assignment
            and assignment[abs(literal)] == (literal > 0)
            for literal in clause
        ):
            return False

    return True


def _choose_branch_variable(
    clauses: list[tuple[int, ...]],
    assignment: Mapping[int, bool],
) -> int:
    """Choose the most frequent unassigned variable deterministically."""

    frequencies: dict[int, int] = {}

    for clause in clauses:
        if any(
            abs(literal) in assignment
            and assignment[abs(literal)] == (literal > 0)
            for literal in clause
        ):
            continue

        for literal in clause:
            variable = abs(literal)
            if variable not in assignment:
                frequencies[variable] = frequencies.get(variable, 0) + 1

    return min(frequencies, key=lambda variable: (-frequencies[variable], variable))


def solve_sat(
    expression: LogicExpression,
    max_nodes: int | None = None,
) -> SATResult:
    """
    Solve a propositional expression using Tseitin CNF encoding and DPLL.

    Args:
        expression: A propositional logic expression.
        max_nodes: Optional positive limit on explored search nodes.

    Returns:
        SATResult with a satisfying assignment, an unsatisfiable status,
        or an unknown status if the node limit is reached.
    """

    if not isinstance(expression, LogicExpression):
        raise TypeError("expression must be a LogicExpression.")

    if max_nodes is not None:
        if (
            isinstance(max_nodes, bool)
            or not isinstance(max_nodes, int)
            or max_nodes <= 0
        ):
            raise ValueError("max_nodes must be a positive integer or None.")

    encoder = _TseitinEncoder()
    clauses = encoder.build(expression)
    explored_nodes = 0
    limit_reached = False

    def search(
        current: dict[int, bool],
    ) -> tuple[bool | None, dict[int, bool] | None]:
        nonlocal explored_nodes, limit_reached

        if max_nodes is not None and explored_nodes >= max_nodes:
            limit_reached = True
            return None, None

        explored_nodes += 1

        current = dict(current)

        if not _unit_propagate(clauses, current):
            return False, None

        if _all_clauses_satisfied(clauses, current):
            return True, current

        variable = _choose_branch_variable(clauses, current)

        for value in (True, False):
            branch = dict(current)
            branch[variable] = value

            result, solution = search(branch)

            if result is True:
                return True, solution

            if result is None:
                return None, None

        return False, None

    status, encoded_assignment = search({})

    if status is None:
        return SATResult(
            status="unknown",
            assignment=None,
            explored_nodes=explored_nodes,
            limit_reached=True,
        )

    if status is False:
        return SATResult(
            status="unsatisfiable",
            assignment=None,
            explored_nodes=explored_nodes,
        )

    assert encoded_assignment is not None

    assignment = {
        name: encoded_assignment.get(variable_id, False)
        for name, variable_id in encoder.variable_ids.items()
    }

    if not expression.evaluate(assignment):
        raise RuntimeError(
            "SAT solver produced an assignment that fails expression verification."
        )

    return SATResult(
        status="satisfiable",
        assignment=assignment,
        explored_nodes=explored_nodes,
    )
