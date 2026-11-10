"""Validated interfaces for neural architecture search."""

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
class SearchParameter:
    """Defines one tunable architecture configuration parameter."""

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

    def validate_value(self, value: object) -> None:
        """Validate a sampled value against this parameter's definition."""

        if self.kind == "continuous":
            numeric = _validate_finite_number(value, self.name)

            if not self.lower <= numeric <= self.upper:
                raise ValueError(f"{self.name} is outside its search bounds.")

        elif self.kind == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{self.name} must be an integer.")

            if not self.lower <= value <= self.upper:
                raise ValueError(f"{self.name} is outside its search bounds.")

        elif value not in self.choices:
            raise ValueError(
                f"{self.name} is not an allowed categorical choice."
            )


@dataclass(frozen=True)
class ArchitectureSearchSpace:
    """Search space and fixed base configuration for one architecture."""

    architecture: str
    base_config: Mapping[str, object]
    parameters: tuple[SearchParameter, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.architecture, str) or not self.architecture.strip():
            raise ValueError("architecture must be a non-empty string.")

        object.__setattr__(
            self, "architecture", self.architecture.strip().lower()
        )

        if not isinstance(self.base_config, Mapping):
            raise TypeError("base_config must be a mapping.")

        base_config = dict(self.base_config)

        if not base_config:
            raise ValueError("base_config cannot be empty.")

        if any(
            not isinstance(name, str) or not name.strip()
            for name in base_config
        ):
            raise ValueError("Base configuration keys must be non-empty strings.")

        if not isinstance(self.parameters, (tuple, list)):
            raise TypeError("parameters must be a tuple or list.")

        parameters = tuple(self.parameters)

        if any(not isinstance(item, SearchParameter) for item in parameters):
            raise TypeError("Every parameter must be a SearchParameter.")

        names = [item.name for item in parameters]

        if len(set(names)) != len(names):
            raise ValueError("Search parameter names must be unique.")

        object.__setattr__(
            self, "base_config", MappingProxyType(base_config)
        )
        object.__setattr__(self, "parameters", parameters)

    def build_config(
        self,
        sampled_values: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Merge sampled values into the architecture's base configuration."""

        if not isinstance(sampled_values, Mapping):
            raise TypeError("sampled_values must be a mapping.")

        expected = {parameter.name for parameter in self.parameters}

        if set(sampled_values) != expected:
            raise ValueError(
                "Sampled values must contain exactly the declared parameters."
            )

        config = dict(self.base_config)

        for parameter in self.parameters:
            value = sampled_values[parameter.name]
            parameter.validate_value(value)
            config[parameter.name] = value

        return MappingProxyType(config)


@dataclass(frozen=True)
class ArchitectureSearchConfig:
    """Controls a neural architecture search run."""

    max_trials: int = 20
    maximize: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.max_trials, bool) or not isinstance(
            self.max_trials, int
        ):
            raise TypeError("max_trials must be an integer.")

        if self.max_trials <= 0:
            raise ValueError("max_trials must be positive.")

        if not isinstance(self.maximize, bool):
            raise TypeError("maximize must be a boolean.")

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise TypeError("seed must be an integer or None.")


@dataclass(frozen=True)
class ArchitectureCandidate:
    """A complete configuration for one architecture."""

    architecture: str
    config: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.architecture, str) or not self.architecture.strip():
            raise ValueError("architecture must be a non-empty string.")

        if not isinstance(self.config, Mapping) or not self.config:
            raise ValueError("config must be a non-empty mapping.")

        config = dict(self.config)

        if any(
            not isinstance(name, str) or not name.strip()
            for name in config
        ):
            raise ValueError("Configuration keys must be non-empty strings.")

        object.__setattr__(
            self, "architecture", self.architecture.strip().lower()
        )
        object.__setattr__(self, "config", MappingProxyType(config))


@dataclass(frozen=True)
class ArchitectureTrial:
    """One evaluated architecture candidate."""

    candidate: ArchitectureCandidate
    score: float
    trial_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, ArchitectureCandidate):
            raise TypeError("candidate must be an ArchitectureCandidate.")

        object.__setattr__(
            self, "score", _validate_finite_number(self.score, "score")
        )

        if isinstance(self.trial_index, bool) or not isinstance(
            self.trial_index, int
        ):
            raise TypeError("trial_index must be an integer.")

        if self.trial_index < 0:
            raise ValueError("trial_index cannot be negative.")


@dataclass(frozen=True)
class ArchitectureSearchResult:
    """Best candidate and history from an architecture search."""

    best_trial: ArchitectureTrial
    trials: tuple[ArchitectureTrial, ...]
    maximize: bool
    converged: bool = False
    algorithm: str = "neural_architecture_search"

    def __post_init__(self) -> None:
        if not isinstance(self.best_trial, ArchitectureTrial):
            raise TypeError("best_trial must be an ArchitectureTrial.")

        if not isinstance(self.trials, (tuple, list)):
            raise TypeError("trials must be a tuple or list.")

        trials = tuple(self.trials)

        if not trials or any(
            not isinstance(item, ArchitectureTrial) for item in trials
        ):
            raise ValueError("trials must contain ArchitectureTrial objects.")

        if self.best_trial not in trials:
            raise ValueError("best_trial must be included in trials.")

        if not isinstance(self.maximize, bool):
            raise TypeError("maximize must be a boolean.")

        if not isinstance(self.converged, bool):
            raise TypeError("converged must be a boolean.")

        if (
            not isinstance(self.algorithm, str)
            or not self.algorithm.strip()
        ):
            raise ValueError("algorithm must be a non-empty string.")

        expected_best = (
            max(trials, key=lambda item: item.score)
            if self.maximize
            else min(trials, key=lambda item: item.score)
        )

        if self.best_trial != expected_best:
            raise ValueError("best_trial does not match the search history.")

        object.__setattr__(self, "trials", trials)
