from __future__ import annotations

import random
from collections.abc import Sequence

from .interfaces import EvolutionConfig, Individual


def _validate_population(
    population: Sequence[Individual],
    config: EvolutionConfig,
) -> tuple[Individual, ...]:
    """Validate a population before selection."""

    if not isinstance(population, Sequence) or isinstance(
        population, (str, bytes)
    ):
        raise TypeError("Population must be a sequence of Individuals.")

    members = tuple(population)

    if len(members) < 2:
        raise ValueError("Population must contain at least two individuals.")

    if any(not isinstance(item, Individual) for item in members):
        raise TypeError("Every population entry must be an Individual.")

    if any(item.fitness is None for item in members):
        raise ValueError("Every individual must have evaluated fitness.")

    if any(len(item.genome) != config.genome_size for item in members):
        raise ValueError("Population genome dimensions must match config.")

    return members


def tournament_selection(
    population: Sequence[Individual],
    config: EvolutionConfig,
    rng: random.Random,
) -> Individual:
    """Select the fittest candidate from a random tournament."""

    members = _validate_population(population, config)

    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an instance of random.Random.")

    competitors = rng.sample(members, config.tournament_size)

    if config.maximize:
        return max(competitors, key=lambda item: item.fitness)

    return min(competitors, key=lambda item: item.fitness)


def roulette_selection(
    population: Sequence[Individual],
    config: EvolutionConfig,
    rng: random.Random,
) -> Individual:
    """Select a candidate using fitness-proportional probabilities."""

    members = _validate_population(population, config)

    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an instance of random.Random.")

    fitness_values = [item.fitness for item in members]

    scale = max(abs(value) for value in fitness_values)

    if scale == 0.0:
        return rng.choice(members)

    normalized = [value / scale for value in fitness_values]

    if config.maximize:
        worst = min(normalized)
        weights = [value - worst for value in normalized]
    else:
        worst = max(normalized)
        weights = [worst - value for value in normalized]

    total_weight = sum(weights)

    if total_weight <= 0.0:
        return rng.choice(members)

    threshold = rng.random() * total_weight
    cumulative = 0.0

    for individual, weight in zip(members, weights):
        cumulative += weight

        if threshold < cumulative:
            return individual

    return members[-1]
