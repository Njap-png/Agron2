from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Sequence


def _validate_finite_number(value: object, label: str) -> float:
    """Validate and normalize a finite real number."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number.")

    normalized = float(value)

    if not isfinite(normalized):
        raise ValueError(f"{label} must be finite.")

    return normalized


def _validate_non_negative_integer(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer.")

    if value < 0:
        raise ValueError(f"{label} cannot be negative.")


def _validate_positive_integer(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer.")

    if value <= 0:
        raise ValueError(f"{label} must be positive.")


def _normalize_genome(genome: Sequence[Real]) -> tuple[float, ...]:
    """Validate a genome and convert it into an immutable tuple."""

    if isinstance(genome, (str, bytes)):
        raise TypeError("Genome must be a sequence of real numbers.")

    try:
        values = tuple(genome)
    except TypeError as exc:
        raise TypeError("Genome must be an iterable of real numbers.") from exc

    if not values:
        raise ValueError("Genome cannot be empty.")

    return tuple(
        _validate_finite_number(value, "Genome values")
        for value in values
    )


def _normalize_bounds(
    bounds: Sequence[Real],
    label: str,
) -> tuple[float, ...]:
    """Validate and normalize a sequence of numerical bounds."""

    if isinstance(bounds, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of real numbers.")

    try:
        values = tuple(bounds)
    except TypeError as exc:
        raise TypeError(
            f"{label} must be an iterable of real numbers."
        ) from exc

    if not values:
        raise ValueError(f"{label} cannot be empty.")

    return tuple(
        _validate_finite_number(value, label)
        for value in values
    )


@dataclass(frozen=True)
class Individual:
    """An immutable candidate solution in an evolutionary population."""

    genome: tuple[float, ...]
    fitness: float | None = None

    def __post_init__(self) -> None:
        normalized_genome = _normalize_genome(self.genome)
        object.__setattr__(self, "genome", normalized_genome)

        if self.fitness is not None:
            object.__setattr__(
                self,
                "fitness",
                _validate_finite_number(self.fitness, "Fitness"),
            )


@dataclass(frozen=True)
class EvolutionConfig:
    """Validated configuration for a genetic algorithm."""

    lower_bounds: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    population_size: int = 50
    generations: int = 100
    maximize: bool = False
    selection_method: str = "tournament"
    crossover_method: str = "single_point"
    mutation_method: str = "gaussian"
    crossover_rate: float = 0.8
    mutation_rate: float = 0.1
    mutation_scale: float = 0.1
    elitism: int = 1
    tournament_size: int = 3
    seed: int | None = None
    target_fitness: float | None = None
    patience: int | None = None

    def __post_init__(self) -> None:
        lower = _normalize_bounds(self.lower_bounds, "Lower bounds")
        upper = _normalize_bounds(self.upper_bounds, "Upper bounds")

        if len(lower) != len(upper):
            raise ValueError(
                "Lower and upper bounds must have equal dimensions."
            )

        for index, (minimum, maximum) in enumerate(zip(lower, upper)):
            if minimum > maximum:
                raise ValueError(
                    f"Lower bound exceeds upper bound at dimension {index}."
                )

        object.__setattr__(self, "lower_bounds", lower)
        object.__setattr__(self, "upper_bounds", upper)

        _validate_positive_integer(self.population_size, "population_size")
        _validate_positive_integer(self.generations, "generations")
        _validate_positive_integer(self.tournament_size, "tournament_size")

        if self.population_size < 2:
            raise ValueError("population_size must be at least 2.")

        if self.tournament_size > self.population_size:
            raise ValueError(
                "tournament_size cannot exceed population_size."
            )

        _validate_non_negative_integer(self.elitism, "elitism")

        if self.elitism >= self.population_size:
            raise ValueError(
                "elitism must be smaller than population_size."
            )

        if not isinstance(self.maximize, bool):
            raise TypeError("maximize must be a boolean.")

        for name, value in (
            ("crossover_rate", self.crossover_rate),
            ("mutation_rate", self.mutation_rate),
        ):
            probability = _validate_finite_number(value, name)

            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")

            object.__setattr__(self, name, probability)

        mutation_scale = _validate_finite_number(
            self.mutation_scale,
            "mutation_scale",
        )

        if mutation_scale < 0:
            raise ValueError("mutation_scale cannot be negative.")

        object.__setattr__(self, "mutation_scale", mutation_scale)

        supported_methods = {
            "selection_method": ("tournament", "roulette"),
            "crossover_method": ("single_point", "uniform"),
            "mutation_method": ("random_reset", "gaussian"),
        }

        for name, allowed in supported_methods.items():
            value = getattr(self, name)

            if not isinstance(value, str) or value not in allowed:
                raise ValueError(
                    f"{name} must be one of: {', '.join(allowed)}."
                )

        if self.seed is not None:
            _validate_non_negative_integer(self.seed, "seed")

        if self.target_fitness is not None:
            object.__setattr__(
                self,
                "target_fitness",
                _validate_finite_number(
                    self.target_fitness,
                    "target_fitness",
                ),
            )

        if self.patience is not None:
            _validate_positive_integer(self.patience, "patience")

    @property
    def genome_size(self) -> int:
        """Return the number of values in each candidate genome."""

        return len(self.lower_bounds)


@dataclass(frozen=True)
class GenerationStats:
    """Fitness statistics collected for one population generation."""

    generation: int
    best_fitness: float
    average_fitness: float
    worst_fitness: float
    evaluations: int
    maximize: bool = False

    def __post_init__(self) -> None:
        _validate_non_negative_integer(self.generation, "generation")
        _validate_positive_integer(self.evaluations, "evaluations")

        if not isinstance(self.maximize, bool):
            raise TypeError("maximize must be a boolean.")

        for name in ("best_fitness", "average_fitness", "worst_fitness"):
            object.__setattr__(
                self,
                name,
                _validate_finite_number(getattr(self, name), name),
            )

        if self.maximize:
            valid_order = (
                self.best_fitness >= self.average_fitness
                >= self.worst_fitness
            )
        else:
            valid_order = (
                self.best_fitness <= self.average_fitness
                <= self.worst_fitness
            )

        if not valid_order:
            raise ValueError(
                "Fitness statistics are inconsistent with the "
                "optimization direction."
            )


@dataclass(frozen=True)
class EvolutionResult:
    """Immutable result returned by an evolutionary algorithm."""

    best_individual: Individual
    population: tuple[Individual, ...]
    history: tuple[GenerationStats, ...]
    generations_completed: int
    evaluations: int
    converged: bool
    algorithm: str = "genetic_algorithm"

    def __post_init__(self) -> None:
        if not isinstance(self.best_individual, Individual):
            raise TypeError("best_individual must be an Individual.")

        if self.best_individual.fitness is None:
            raise ValueError(
                "best_individual must have an evaluated fitness."
            )

        if not isinstance(self.population, (tuple, list)):
            raise TypeError("population must be a tuple or list.")

        population = tuple(self.population)

        if not population:
            raise ValueError("population cannot be empty.")

        if any(not isinstance(item, Individual) for item in population):
            raise TypeError("Every population entry must be an Individual.")

        if any(item.fitness is None for item in population):
            raise ValueError("Every population member must be evaluated.")

        object.__setattr__(self, "population", population)

        if not isinstance(self.history, (tuple, list)):
            raise TypeError("history must be a tuple or list.")

        history = tuple(self.history)

        if any(not isinstance(item, GenerationStats) for item in history):
            raise TypeError(
                "Every history entry must be GenerationStats."
            )

        if any(
            current.generation <= previous.generation
            for previous, current in zip(history, history[1:])
        ):
            raise ValueError(
                "Generation history must be in strictly increasing order."
            )

        object.__setattr__(self, "history", history)

        _validate_non_negative_integer(
            self.generations_completed,
            "generations_completed",
        )
        _validate_non_negative_integer(self.evaluations, "evaluations")

        if not isinstance(self.converged, bool):
            raise TypeError("converged must be a boolean.")

        if (
            not isinstance(self.algorithm, str)
            or not self.algorithm.strip()
        ):
            raise ValueError("algorithm must be a non-empty string.")

        if history and history[-1].generation > self.generations_completed:
            raise ValueError(
                "History cannot contain a generation beyond "
                "generations_completed."
            )
