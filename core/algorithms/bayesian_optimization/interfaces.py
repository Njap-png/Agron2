"""Validated interfaces for Bayesian optimization."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Mapping


def _validate_finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number.")

    normalized = float(value)

    if not isfinite(normalized):
        raise ValueError(f"{label} must be finite.")

    return normalized


@dataclass(frozen=True)
class Parameter:
    """Defines one parameter in a Bayesian optimization search space."""

    name: str
    kind: str
    lower: float | None = None
    upper: float | None = None
    choices: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Parameter name must be a non-empty string.")

        if self.kind not in ("continuous", "integer", "categorical"):
            raise ValueError(
                "Parameter kind must be continuous, integer, or categorical."
            )

        if self.kind in ("continuous", "integer"):
            lower = _validate_finite_number(
                self.lower, f"{self.name}.lower"
            )
            upper = _validate_finite_number(
                self.upper, f"{self.name}.upper"
            )

            if lower >= upper:
                raise ValueError("Parameter lower bound must be below upper bound.")

            if self.kind == "integer":
                if not lower.is_integer() or not upper.is_integer():
                    raise ValueError("Integer parameter bounds must be integers.")

                lower = int(lower)
                upper = int(upper)

            if self.choices:
                raise ValueError(
                    "Numeric parameters cannot define categorical choices."
                )

            object.__setattr__(self, "lower", lower)
            object.__setattr__(self, "upper", upper)
            object.__setattr__(self, "choices", ())

        else:
            if self.lower is not None or self.upper is not None:
                raise ValueError(
                    "Categorical parameters cannot define numeric bounds."
                )

            if not isinstance(self.choices, (tuple, list)):
                raise TypeError("Categorical choices must be a tuple or list.")

            choices = tuple(self.choices)

            if not choices:
                raise ValueError("Categorical parameters need at least one choice.")

            try:
                if len(set(choices)) != len(choices):
                    raise ValueError("Categorical choices must be unique.")
            except TypeError as exc:
                raise TypeError("Categorical choices must be hashable.") from exc

            object.__setattr__(self, "choices", choices)


@dataclass(frozen=True)
class SearchSpace:
    """Immutable collection of named optimization parameters."""

    parameters: tuple[Parameter, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, (tuple, list)):
            raise TypeError("parameters must be a tuple or list.")

        parameters = tuple(self.parameters)

        if not parameters:
            raise ValueError("Search space cannot be empty.")

        if any(not isinstance(item, Parameter) for item in parameters):
            raise TypeError("Every search-space item must be a Parameter.")

        names = [item.name for item in parameters]

        if len(set(names)) != len(names):
            raise ValueError("Parameter names must be unique.")

        object.__setattr__(self, "parameters", parameters)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(parameter.name for parameter in self.parameters)

    def validate_candidate(
        self,
        candidate: Mapping[str, object],
    ) -> None:
        if not isinstance(candidate, Mapping):
            raise TypeError("Candidate must be a mapping.")

        if set(candidate) != set(self.names):
            raise ValueError(
                "Candidate must contain exactly these parameters: "
                + ", ".join(self.names)
            )

        for parameter in self.parameters:
            value = candidate[parameter.name]

            if parameter.kind == "continuous":
                numeric = _validate_finite_number(
                    value, parameter.name
                )
                if not parameter.lower <= numeric <= parameter.upper:
                    raise ValueError(
                        f"{parameter.name} is outside its search bounds."
                    )

            elif parameter.kind == "integer":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(
                        f"{parameter.name} must be an integer."
                    )
                if not parameter.lower <= value <= parameter.upper:
                    raise ValueError(
                        f"{parameter.name} is outside its search bounds."
                    )

            elif value not in parameter.choices:
                raise ValueError(
                    f"{parameter.name} is not an allowed categorical choice."
                )


@dataclass(frozen=True)
class Observation:
    """One candidate and its measured objective value."""

    candidate: Mapping[str, object]
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, Mapping):
            raise TypeError("candidate must be a mapping.")

        candidate = dict(self.candidate)

        if not candidate:
            raise ValueError("candidate cannot be empty.")

        if any(not isinstance(name, str) or not name.strip() for name in candidate):
            raise ValueError("Candidate parameter names must be non-empty strings.")

        object.__setattr__(
            self, "candidate", MappingProxyType(candidate)
        )
        object.__setattr__(
            self, "value", _validate_finite_number(self.value, "value")
        )


@dataclass(frozen=True)
class BayesianOptimizationConfig:
    """Configuration for a Bayesian optimization run."""

    n_initial_points: int = 5
    n_iterations: int = 25
    acquisition: str = "ei"
    exploration: float = 0.01
    beta: float = 2.0
    noise: float = 1e-6
    length_scale: float = 1.0
    candidate_pool_size: int = 1000
    maximize: bool = False
    seed: int | None = None
    patience: int | None = None
    min_improvement: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "n_initial_points",
            "n_iterations",
            "candidate_pool_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if self.acquisition not in ("ei", "ucb", "lcb"):
            raise ValueError("acquisition must be 'ei', 'ucb', or 'lcb'.")

        for name in (
            "exploration",
            "beta",
            "noise",
            "length_scale",
            "min_improvement",
        ):
            value = _validate_finite_number(
                getattr(self, name), name
            )
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")
            object.__setattr__(self, name, value)

        if self.noise <= 0 or self.length_scale <= 0:
            raise ValueError("noise and length_scale must be positive.")

        if not isinstance(self.maximize, bool):
            raise TypeError("maximize must be a boolean.")

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise TypeError("seed must be an integer or None.")

        if self.patience is not None:
            if isinstance(self.patience, bool) or not isinstance(self.patience, int):
                raise TypeError("patience must be an integer or None.")
            if self.patience <= 0:
                raise ValueError("patience must be positive.")


@dataclass(frozen=True)
class OptimizationResult:
    """Result and history of a Bayesian optimization run."""

    best_candidate: Mapping[str, object]
    best_value: float
    observations: tuple[Observation, ...]
    iterations_completed: int
    converged: bool
    algorithm: str = "bayesian_optimization"

    def __post_init__(self) -> None:
        if not isinstance(self.best_candidate, Mapping) or not self.best_candidate:
            raise ValueError("best_candidate must be a non-empty mapping.")

        if not isinstance(self.observations, (tuple, list)):
            raise TypeError("observations must be a tuple or list.")

        observations = tuple(self.observations)

        if not observations or any(
            not isinstance(item, Observation) for item in observations
        ):
            raise ValueError("observations must contain Observation objects.")

        if isinstance(self.iterations_completed, bool) or not isinstance(
            self.iterations_completed, int
        ):
            raise TypeError("iterations_completed must be an integer.")

        if not 0 <= self.iterations_completed < len(observations):
            raise ValueError(
                "iterations_completed must be non-negative and smaller "
                "than the number of observations."
            )

        if not isinstance(self.converged, bool):
            raise TypeError("converged must be a boolean.")

        if not isinstance(self.algorithm, str) or not self.algorithm.strip():
            raise ValueError("algorithm must be a non-empty string.")

        best_value = _validate_finite_number(self.best_value, "best_value")
        best_candidate = dict(self.best_candidate)

        if not any(
            dict(item.candidate) == best_candidate and item.value == best_value
            for item in observations
        ):
            raise ValueError(
                "best_candidate and best_value must match an observation."
            )

        object.__setattr__(
            self,
            "best_candidate",
            MappingProxyType(best_candidate),
        )
        object.__setattr__(self, "best_value", best_value)
        object.__setattr__(self, "observations", observations)
