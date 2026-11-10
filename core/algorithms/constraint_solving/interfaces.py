from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Hashable, Mapping


VariableName = str
DomainValue = Hashable
Assignment = Mapping[VariableName, DomainValue]


def _validate_variable_name(name: object) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Variable names must be non-empty strings.")


def _validate_hashable(value: object, label: str) -> None:
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(f"{label} must be hashable.") from exc


@dataclass(frozen=True)
class Constraint:
    """A constraint over a named set of variables."""

    scope: tuple[VariableName, ...]
    predicate: Callable[[Assignment], bool]
    name: str = "constraint"

    def __post_init__(self) -> None:
        if not isinstance(self.scope, (tuple, list)):
            raise TypeError("Constraint scope must be a tuple or list.")

        scope = tuple(self.scope)

        if not scope:
            raise ValueError("Constraint scope cannot be empty.")

        for variable in scope:
            _validate_variable_name(variable)

        if len(set(scope)) != len(scope):
            raise ValueError("Constraint scope cannot contain duplicates.")

        if not callable(self.predicate):
            raise TypeError("Constraint predicate must be callable.")

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Constraint name must be a non-empty string.")

        object.__setattr__(self, "scope", scope)

    def is_satisfied(self, assignment: Assignment) -> bool:
        """Evaluate the constraint when all scoped variables are assigned."""

        if not isinstance(assignment, Mapping):
            raise TypeError("assignment must be a mapping.")

        missing = set(self.scope).difference(assignment)
        if missing:
            raise ValueError(
                "Cannot evaluate constraint; missing variables: "
                + ", ".join(sorted(missing))
            )

        result = self.predicate(assignment)

        if not isinstance(result, bool):
            raise TypeError("Constraint predicate must return a boolean.")

        return result


@dataclass(frozen=True)
class ConstraintProblem:
    """A finite-domain constraint satisfaction problem."""

    domains: Mapping[VariableName, tuple[DomainValue, ...]]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.domains, Mapping):
            raise TypeError("domains must be a mapping.")

        normalized_domains = {}

        for variable, raw_domain in self.domains.items():
            _validate_variable_name(variable)

            if isinstance(raw_domain, (str, bytes)):
                raise TypeError(
                    f"Domain for '{variable}' must be an iterable "
                    "of values, not a string."
                )

            try:
                domain = tuple(raw_domain)
            except TypeError as exc:
                raise TypeError(
                    f"Domain for '{variable}' must be iterable."
                ) from exc

            if not domain:
                raise ValueError(
                    f"Domain for '{variable}' cannot be empty."
                )

            for value in domain:
                _validate_hashable(
                    value,
                    f"Values in domain for '{variable}'",
                )

            if len(set(domain)) != len(domain):
                raise ValueError(
                    f"Domain for '{variable}' contains duplicate values."
                )

            normalized_domains[variable] = domain

        if not isinstance(self.constraints, (tuple, list)):
            raise TypeError("constraints must be a tuple or list.")

        constraints = tuple(self.constraints)

        for constraint in constraints:
            if not isinstance(constraint, Constraint):
                raise TypeError(
                    "Every problem constraint must be a Constraint."
                )

            unknown = set(constraint.scope).difference(normalized_domains)
            if unknown:
                raise ValueError(
                    "Constraint references unknown variables: "
                    + ", ".join(sorted(unknown))
                )

        object.__setattr__(
            self,
            "domains",
            MappingProxyType(normalized_domains),
        )
        object.__setattr__(self, "constraints", constraints)

    @property
    def variables(self) -> tuple[VariableName, ...]:
        """Return problem variables in deterministic insertion order."""

        return tuple(self.domains)

    def validate_assignment(
        self,
        assignment: Assignment,
        *,
        require_complete: bool = False,
    ) -> None:
        """Validate assigned variables and values against their domains."""

        if not isinstance(assignment, Mapping):
            raise TypeError("assignment must be a mapping.")

        unknown = set(assignment).difference(self.domains)
        if unknown:
            raise ValueError(
                "Assignment contains unknown variables: "
                + ", ".join(sorted(str(name) for name in unknown))
            )

        for variable, value in assignment.items():
            _validate_variable_name(variable)
            _validate_hashable(value, f"Assignment value for '{variable}'")

            if value not in self.domains[variable]:
                raise ValueError(
                    f"Value {value!r} is outside the domain of '{variable}'."
                )

        if require_complete:
            missing = set(self.domains).difference(assignment)
            if missing:
                raise ValueError(
                    "Incomplete assignment; missing variables: "
                    + ", ".join(sorted(missing))
                )

    def is_consistent(self, assignment: Assignment) -> bool:
        """Check all constraints whose variables are currently assigned."""

        self.validate_assignment(assignment)

        for constraint in self.constraints:
            if set(constraint.scope).issubset(assignment):
                if not constraint.is_satisfied(assignment):
                    return False

        return True

    def is_solution(self, assignment: Assignment) -> bool:
        """Return whether an assignment is complete and satisfies all rules."""

        self.validate_assignment(assignment, require_complete=True)
        return self.is_consistent(assignment)


@dataclass(frozen=True)
class CSPResult:
    """Standard result returned by a CSP solving algorithm."""

    solved: bool
    assignment: Assignment | None
    explored_nodes: int
    backtracks: int
    algorithm: str
    limit_reached: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.solved, bool):
            raise TypeError("solved must be a boolean.")

        if not isinstance(self.limit_reached, bool):
            raise TypeError("limit_reached must be a boolean.")

        if self.solved and self.limit_reached:
            raise ValueError(
                "A successful result cannot have limit_reached=True."
            )

        if self.solved:
            if not isinstance(self.assignment, Mapping):
                raise ValueError(
                    "A successful result must contain an assignment."
                )

            object.__setattr__(
                self,
                "assignment",
                MappingProxyType(dict(self.assignment)),
            )
        elif self.assignment is not None:
            raise ValueError(
                "An unsuccessful result must have assignment=None."
            )

        for name, value in (
            ("explored_nodes", self.explored_nodes),
            ("backtracks", self.backtracks),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value < 0:
                raise ValueError(f"{name} cannot be negative.")

        if not isinstance(self.algorithm, str) or not self.algorithm.strip():
            raise ValueError("algorithm must be a non-empty string.")
