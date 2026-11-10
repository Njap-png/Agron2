from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from types import MappingProxyType
from typing import Hashable

from core.algorithms.constraint_solving.interfaces import (
    Assignment,
    ConstraintProblem,
    VariableName,
)


DomainState = Mapping[VariableName, tuple[Hashable, ...]]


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
        try:
            values = tuple(domains[variable])
        except TypeError as exc:
            raise TypeError(
                f"Domain for '{variable}' must be iterable."
            ) from exc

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


def _has_support(
    constraint,
    variable: VariableName,
    candidate: Hashable,
    assignment: Assignment,
    domains: DomainState,
) -> bool:
    trial = dict(assignment)
    trial[variable] = candidate

    remaining = [
        other
        for other in constraint.scope
        if other not in trial
    ]

    if not remaining:
        return constraint.is_satisfied(trial)

    combinations = product(
        *(domains[other] for other in remaining)
    )

    for values in combinations:
        complete_assignment = dict(trial)
        complete_assignment.update(zip(remaining, values))

        if constraint.is_satisfied(complete_assignment):
            return True

    return False


def forward_check(
    problem: ConstraintProblem,
    assignment: Assignment,
    domains: DomainState | None = None,
) -> DomainState | None:
    """Prune unsupported values in constraints touched by an assignment.

    Supports constraints with any number of variables.

    Returns a read-only mapping of reduced domains, or None when
    the assignment is inconsistent or a domain becomes empty.

    The original problem and supplied domains are never modified.
    """

    if not isinstance(problem, ConstraintProblem):
        raise TypeError("problem must be a ConstraintProblem.")

    problem.validate_assignment(assignment)

    working_domains = _normalize_domains(problem, domains)

    for variable, value in assignment.items():
        if value not in working_domains[variable]:
            return None

        working_domains[variable] = (value,)

    for constraint in problem.constraints:
        if not set(constraint.scope).intersection(assignment):
            continue

        if set(constraint.scope).issubset(assignment):
            if not constraint.is_satisfied(assignment):
                return None
            continue

        for variable in constraint.scope:
            if variable in assignment:
                continue

            supported_values = tuple(
                candidate
                for candidate in working_domains[variable]
                if _has_support(
                    constraint,
                    variable,
                    candidate,
                    assignment,
                    working_domains,
                )
            )

            working_domains[variable] = supported_values

            if not supported_values:
                return None

    return MappingProxyType(working_domains)
