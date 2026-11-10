from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from core.algorithms.constraint_solving.interfaces import (
    CSPResult,
    ConstraintProblem,
    VariableName,
)
from core.algorithms.constraint_solving.propagation import forward_check as propagate
from core.algorithms.constraint_solving.heuristics import (
    degree_heuristic,
    least_constraining_value,
    minimum_remaining_values,
)


VariableSelector = Callable[
    [ConstraintProblem, Mapping[VariableName, object], Mapping[VariableName, Sequence[object]]],
    VariableName,
]

ValueOrdering = Callable[
    [ConstraintProblem, VariableName, Sequence[object], Mapping[VariableName, object]],
    Sequence[object],
]


def _select_unassigned_variable(
    problem: ConstraintProblem,
    assignment: Mapping[VariableName, object],
    domains: Mapping[VariableName, Sequence[object]],
    strategy: str,
) -> VariableName:
    unassigned = [
        variable
        for variable in problem.variables
        if variable not in assignment
    ]

    if strategy == "mrv":
        return minimum_remaining_values(problem, assignment, domains)

    if strategy == "degree":
        return degree_heuristic(problem, assignment)

    return unassigned[0]


def backtracking_search(
    problem: ConstraintProblem,
    *,
    variable_ordering: str = "default",
    value_ordering: ValueOrdering | str | None = None,
    variable_selector: VariableSelector | None = None,
    max_nodes: int | None = None,
    forward_checking: bool = False,
) -> CSPResult:
    """Solve a finite-domain CSP using recursive backtracking.

    Supported variable orderings:
    - default: problem insertion order
    - mrv: minimum remaining values
    - degree: highest number of distinct unassigned neighbors

    Value ordering:
    - None: preserve domain insertion order
    - "lcv": least-constraining-value heuristic
    - callable: custom value-ordering callback

    Forward checking optionally prunes unsupported values after
    every assignment. Each search branch receives independent domains.
    """

    if not isinstance(problem, ConstraintProblem):
        raise TypeError("problem must be a ConstraintProblem.")

    if not isinstance(variable_ordering, str):
        raise TypeError("variable_ordering must be a string.")

    if variable_ordering not in {"default", "mrv", "degree"}:
        raise ValueError(
            "variable_ordering must be 'default', 'mrv', or 'degree'."
        )

    if variable_selector is not None and not callable(variable_selector):
        raise TypeError("variable_selector must be callable.")

    if isinstance(value_ordering, str):
        if value_ordering != "lcv":
            raise ValueError("value_ordering must be None, 'lcv', or callable.")
    elif value_ordering is not None and not callable(value_ordering):
        raise TypeError("value_ordering must be None, 'lcv', or callable.")

    if not isinstance(forward_checking, bool):
        raise TypeError("forward_checking must be a boolean.")

    if max_nodes is not None:
        if isinstance(max_nodes, bool) or not isinstance(max_nodes, int):
            raise TypeError("max_nodes must be an integer or None.")
        if max_nodes < 1:
            raise ValueError("max_nodes must be at least 1.")

    assignment: dict[VariableName, object] = {}

    initial_domains = {
        variable: tuple(values)
        for variable, values in problem.domains.items()
    }

    explored_nodes = 0
    backtracks = 0
    limit_reached = False

    def search(
        current_domains: dict[VariableName, tuple[object, ...]],
    ) -> bool:
        nonlocal explored_nodes, backtracks, limit_reached

        if len(assignment) == len(problem.variables):
            return problem.is_solution(assignment)

        if max_nodes is not None and explored_nodes >= max_nodes:
            limit_reached = True
            return False

        readonly_domains = MappingProxyType(current_domains)

        if variable_selector is not None:
            variable = variable_selector(
                problem,
                MappingProxyType(dict(assignment)),
                readonly_domains,
            )

            try:
                valid_variable = (
                    variable in current_domains
                    and variable not in assignment
                )
            except TypeError:
                valid_variable = False

            if not valid_variable:
                raise ValueError(
                    "variable_selector must return an unassigned problem variable."
                )
        else:
            variable = _select_unassigned_variable(
                problem,
                assignment,
                current_domains,
                variable_ordering,
            )

        values = current_domains[variable]

        if value_ordering == "lcv":
            ordered = least_constraining_value(
                problem,
                variable,
                assignment,
                current_domains,
            )
        elif callable(value_ordering):
            ordered = value_ordering(
                problem,
                variable,
                values,
                MappingProxyType(dict(assignment)),
            )

        if value_ordering is not None:
            if isinstance(ordered, (str, bytes)):
                raise TypeError(
                    "value_ordering must return a sequence of domain values."
                )

            try:
                ordered = tuple(ordered)
            except TypeError as exc:
                raise TypeError(
                    "value_ordering must return an iterable."
                ) from exc

            try:
                valid_values = (
                    len(ordered) == len(values)
                    and len(set(ordered)) == len(ordered)
                    and set(ordered) == set(values)
                )
            except TypeError:
                valid_values = False

            if not valid_values:
                raise ValueError(
                    "value_ordering must return every domain value exactly once."
                )

            values = ordered

        explored_nodes += 1

        for value in values:
            assignment[variable] = value

            if not problem.is_consistent(assignment):
                del assignment[variable]
                continue

            next_domains = current_domains

            if forward_checking:
                next_domains = dict(current_domains)
                next_domains[variable] = (value,)

                reduced = propagate(
                    problem,
                    assignment,
                    next_domains,
                )

                if reduced is None:
                    del assignment[variable]
                    continue

                next_domains = dict(reduced)

            if search(next_domains):
                return True

            del assignment[variable]

            if limit_reached:
                return False

        backtracks += 1
        return False

    solved = search(initial_domains)

    return CSPResult(
        solved=solved,
        assignment=dict(assignment) if solved else None,
        explored_nodes=explored_nodes,
        backtracks=backtracks,
        algorithm=(
            "backtracking+forward_checking"
            if forward_checking
            else "backtracking"
        ),
        limit_reached=limit_reached,
    )
