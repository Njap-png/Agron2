from __future__ import annotations

import random

from .interfaces import EvolutionConfig, Individual


def _validate_parents(
    parent_a: Individual,
    parent_b: Individual,
    config: EvolutionConfig,
    rng: random.Random,
) -> None:
    """Validate crossover inputs."""

    if not isinstance(parent_a, Individual):
        raise TypeError("parent_a must be an Individual.")

    if not isinstance(parent_b, Individual):
        raise TypeError("parent_b must be an Individual.")

    if not isinstance(config, EvolutionConfig):
        raise TypeError("config must be an EvolutionConfig.")

    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an instance of random.Random.")

    for parent in (parent_a, parent_b):
        if len(parent.genome) != config.genome_size:
            raise ValueError(
                "Parent genome dimensions must match config."
            )

        if any(
            value < lower or value > upper
            for value, lower, upper in zip(
                parent.genome,
                config.lower_bounds,
                config.upper_bounds,
            )
        ):
            raise ValueError(
                "Parent genome contains values outside configured bounds."
            )


def _make_child(
    genome: tuple[float, ...],
) -> Individual:
    """Create an unevaluated child from a genome."""

    return Individual(genome=genome)


def single_point_crossover(
    parent_a: Individual,
    parent_b: Individual,
    config: EvolutionConfig,
    rng: random.Random,
) -> tuple[Individual, Individual]:
    """Create two children by exchanging genes after one crossover point."""

    _validate_parents(parent_a, parent_b, config, rng)

    size = config.genome_size

    if size < 2:
        return (
            _make_child(parent_a.genome),
            _make_child(parent_b.genome),
        )

    point = rng.randint(1, size - 1)

    child_a = parent_a.genome[:point] + parent_b.genome[point:]
    child_b = parent_b.genome[:point] + parent_a.genome[point:]

    return _make_child(child_a), _make_child(child_b)


def uniform_crossover(
    parent_a: Individual,
    parent_b: Individual,
    config: EvolutionConfig,
    rng: random.Random,
) -> tuple[Individual, Individual]:
    """Create two children by independently exchanging each gene."""

    _validate_parents(parent_a, parent_b, config, rng)

    child_a = []
    child_b = []

    for gene_a, gene_b in zip(parent_a.genome, parent_b.genome):
        if rng.random() < 0.5:
            child_a.append(gene_a)
            child_b.append(gene_b)
        else:
            child_a.append(gene_b)
            child_b.append(gene_a)

    return _make_child(tuple(child_a)), _make_child(tuple(child_b))
