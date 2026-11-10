from __future__ import annotations

import random

from .interfaces import EvolutionConfig, Individual


def _validate_mutation_inputs(
    individual: Individual,
    config: EvolutionConfig,
    rng: random.Random,
) -> None:
    """Validate mutation inputs."""

    if not isinstance(individual, Individual):
        raise TypeError("individual must be an Individual.")

    if not isinstance(config, EvolutionConfig):
        raise TypeError("config must be an EvolutionConfig.")

    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an instance of random.Random.")

    if len(individual.genome) != config.genome_size:
        raise ValueError("Genome dimensions must match config.")

    if any(
        value < lower or value > upper
        for value, lower, upper in zip(
            individual.genome,
            config.lower_bounds,
            config.upper_bounds,
        )
    ):
        raise ValueError(
            "Genome contains values outside configured bounds."
        )


def random_reset_mutation(
    individual: Individual,
    config: EvolutionConfig,
    rng: random.Random,
) -> Individual:
    """Replace selected genes with uniformly sampled bounded values."""

    _validate_mutation_inputs(individual, config, rng)

    mutated = []

    for value, lower, upper in zip(
        individual.genome,
        config.lower_bounds,
        config.upper_bounds,
    ):
        if rng.random() < config.mutation_rate:
            mutated.append(rng.uniform(lower, upper))
        else:
            mutated.append(value)

    return Individual(tuple(mutated))


def gaussian_mutation(
    individual: Individual,
    config: EvolutionConfig,
    rng: random.Random,
) -> Individual:
    """Add Gaussian noise to selected genes and clamp to their bounds."""

    _validate_mutation_inputs(individual, config, rng)

    mutated = []

    for value, lower, upper in zip(
        individual.genome,
        config.lower_bounds,
        config.upper_bounds,
    ):
        if rng.random() < config.mutation_rate:
            candidate = value + rng.gauss(0.0, config.mutation_scale)
            candidate = max(lower, min(upper, candidate))
            mutated.append(candidate)
        else:
            mutated.append(value)

    return Individual(tuple(mutated))
