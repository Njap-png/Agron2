from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Hashable

from core.algorithms.constraint_solving.interfaces import (
    Assignment,
    ConstraintProblem,
    VariableName,
)


DomainState = Mapping[VariableName, Sequence[Hashable]]


def _unassigned_variables(
    problem: ConstraintProblem,
    assignment: Assignment,
) -> tuple[VariableName, ...]:
    if not isinstance(problem, ConstraintProblem):
        raise TypeError("problem must be a ConstraintProblem.")

    problem.validate_assignment(assignment)

    return tuple(
        variable
        for variable in problem.variables
        if variable not in assignment
    )


def _normalize_domains(
    problem: ConstraintProblem,
    domains: DomainState | None,
) -> dict[VariableName, tuple[Hashable, ...]]:
    if domains is None:
        return {
            variable: tuple(values)
            for variable, values in problem.domains.items()
        }

    if not isinstance(domains, Mapping):
        raise TypeError("domains must be a mapping or None.")

    if set(domains) != set(problem.variables):
        raise ValueError(
            "domains must contain exactly the problem variables."
        )

    normalized = {}

    for variable in problem.variables:
        values = tuple(domains[variable])

        if not values:
            raise ValueError(
                f"Domain for '{variable}' cannot be empty."
            )

        for value in values:
            try:
                hash(value)
            except TypeError as exc:
                raise TypeError(
                    f"Domain values for '{variable}' must be hashable."
                ) from exc

            if value not in problem.domains[variable]:
                raise ValueError(
                    f"Value {value!r} is outside the original "
                    f"domain of '{variable}'."
                )

        if len(set(values)) != len(values):
            raise ValueError(
                f"Domain for '{variable}' contains duplicate values."
            )

        normalized[variable] = values

    return normalized


def minimum_remaining_values(
    problem: ConstraintProblem,
    assignment: Assignment,
    domains: DomainState | None = None,
) -> VariableName:
    """Select the unassigned variable with the smallest current domain."""

    unassigned = _unassigned_variables(problem, assignment)

    if not unassigned:
        raise ValueError("No unassigned variables remain.")

    current_domains = _normalize_domains(problem, domains)

    return min(
        unassigned,
        key=lambda variable: (
            len(current_domains[variable]),
            problem.variables.index(variable),
        ),
    )


def degree_heuristic(
    problem: ConstraintProblem,
    assignment: Assignment,
) -> VariableName:
    """Select the variable with the most distinct unassigned neighbors."""

    unassigned = _unassigned_variables(problem, assignment)

    if not unassigned:
        raise ValueError("No unassigned variables remain.")

    def degree(variable: VariableName) -> int:
        neighbors = {
            other
            for constraint in problem.constraints
            if variable in constraint.scope
            for other in constraint.scope
            if other != variable and other not in assignment
        }
        return len(neighbors)

    return max(
        unassigned,
        key=lambda variable: (
            degree(variable),
            -problem.variables.index(variable),
        ),
    )


def least_constraining_value(
    problem: ConstraintProblem,
    variable: VariableName,
    assignment: Assignment,
    domains: DomainState | None = None,
) -> tuple[Hashable, ...]:
    """Order values by how few neighboring domain values they eliminate."""

    from core.algorithms.constraint_solving.propagation import forward_check

    if not isinstance(problem, ConstraintProblem):
        raise TypeError("problem must be a ConstraintProblem.")

    problem.validate_assignment(assignment)

    if variable not in problem.domains:
        raise ValueError("variable must belong to the problem.")

    if variable in assignment:
        raise ValueError("variable must be unassigned.")

    current_domains = _normalize_domains(problem, domains)
    values = current_domains[variable]

    neighbors = {
        other
        for constraint in problem.constraints
        if variable in constraint.scope
        for other in constraint.scope
        if other != variable and other not in assignment
    }

    scored_values = []

    for candidate in values:
        trial = dict(assignment)
        trial[variable] = candidate

        reduced = forward_check(problem, trial, current_domains)

        if reduced is None:
            score = float("inf")
        else:
            score = sum(
                len(current_domains[neighbor]) - len(reduced[neighbor])
                for neighbor in neighbors
            )

        scored_values.append((score, values.index(candidate), candidate))

    return tuple(
        candidate
        for _, _, candidate in sorted(scored_values)
    )
