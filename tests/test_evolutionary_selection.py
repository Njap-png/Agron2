import random

import pytest

from core.algorithms.evolutionary.interfaces import (
    EvolutionConfig,
    Individual,
)
from core.algorithms.evolutionary.selection import (
    roulette_selection,
    tournament_selection,
)


def make_config(**overrides):
    values = {
        "lower_bounds": [-10],
        "upper_bounds": [10],
        "population_size": 4,
        "tournament_size": 3,
    }
    values.update(overrides)
    return EvolutionConfig(**values)


def make_population(fitness_values):
    return tuple(
        Individual([index], fitness=fitness)
        for index, fitness in enumerate(fitness_values)
    )


def test_tournament_selects_best_for_minimization():
    population = make_population([10, 2, 7, 5])
    config = make_config()

    selected = tournament_selection(
        population,
        config,
        random.Random(42),
    )

    assert selected.fitness == 2


def test_tournament_selects_best_for_maximization():
    population = make_population([10, 2, 7, 5])
    config = make_config(maximize=True)

    selected = tournament_selection(
        population,
        config,
        random.Random(42),
    )

    assert selected.fitness == 10


def test_tournament_handles_negative_minimization_fitness():
    population = make_population([-10, -2, -7, -5])
    config = make_config()

    selected = tournament_selection(
        population,
        config,
        random.Random(42),
    )

    assert selected.fitness == -10


def test_tournament_handles_negative_maximization_fitness():
    population = make_population([-10, -2, -7, -5])
    config = make_config(maximize=True)

    selected = tournament_selection(
        population,
        config,
        random.Random(42),
    )

    assert selected.fitness == -2


def test_tournament_is_reproducible():
    population = make_population([10, 2, 7, 5])
    config = make_config()

    first = tournament_selection(
        population,
        config,
        random.Random(123),
    )
    second = tournament_selection(
        population,
        config,
        random.Random(123),
    )

    assert first == second


def test_tournament_returns_population_member():
    population = make_population([10, 2, 7, 5])

    selected = tournament_selection(
        population,
        make_config(),
        random.Random(42),
    )

    assert selected in population


def test_roulette_selects_best_when_only_one_has_weight_minimize():
    population = make_population([0, 10, 10, 10])
    config = make_config()

    for seed in range(20):
        selected = roulette_selection(
            population,
            config,
            random.Random(seed),
        )
        assert selected.fitness == 0


def test_roulette_selects_best_when_only_one_has_weight_maximize():
    population = make_population([-10, -10, -10, 0])
    config = make_config(maximize=True)

    for seed in range(20):
        selected = roulette_selection(
            population,
            config,
            random.Random(seed),
        )
        assert selected.fitness == 0


def test_roulette_handles_negative_minimization_fitness():
    population = make_population([-10, -2, -7, -5])
    config = make_config()

    selected = roulette_selection(
        population,
        config,
        random.Random(42),
    )

    assert selected in population


def test_roulette_handles_negative_maximization_fitness():
    population = make_population([-10, -2, -7, -5])
    config = make_config(maximize=True)

    selected = roulette_selection(
        population,
        config,
        random.Random(42),
    )

    assert selected in population


def test_roulette_returns_member_for_equal_fitness():
    population = make_population([5, 5, 5, 5])
    config = make_config()

    selected = roulette_selection(
        population,
        config,
        random.Random(42),
    )

    assert selected in population


def test_roulette_is_reproducible():
    population = make_population([10, 2, 7, 5])
    config = make_config()

    first = roulette_selection(
        population,
        config,
        random.Random(123),
    )
    second = roulette_selection(
        population,
        config,
        random.Random(123),
    )

    assert first == second


@pytest.mark.parametrize(
    "selection",
    [tournament_selection, roulette_selection],
)
def test_selection_rejects_empty_population(selection):
    with pytest.raises(ValueError):
        selection([], make_config(), random.Random(42))


@pytest.mark.parametrize(
    "selection",
    [tournament_selection, roulette_selection],
)
def test_selection_rejects_single_member_population(selection):
    with pytest.raises(ValueError):
        selection(
            make_population([1]),
            make_config(),
            random.Random(42),
        )


@pytest.mark.parametrize(
    "selection",
    [tournament_selection, roulette_selection],
)
def test_selection_rejects_unevaluated_individual(selection):
    population = (
        Individual([1], fitness=1),
        Individual([2]),
    )

    with pytest.raises(ValueError, match="evaluated fitness"):
        selection(population, make_config(), random.Random(42))


@pytest.mark.parametrize(
    "selection",
    [tournament_selection, roulette_selection],
)
def test_selection_rejects_wrong_genome_dimension(selection):
    population = (
        Individual([1, 2], fitness=1),
        Individual([3, 4], fitness=2),
    )

    with pytest.raises(ValueError, match="dimensions"):
        selection(population, make_config(), random.Random(42))


@pytest.mark.parametrize(
    "selection",
    [tournament_selection, roulette_selection],
)
def test_selection_rejects_invalid_population_entry(selection):
    with pytest.raises(TypeError):
        selection(
            ["invalid", "invalid"],
            make_config(),
            random.Random(42),
        )


@pytest.mark.parametrize(
    "selection",
    [tournament_selection, roulette_selection],
)
def test_selection_rejects_invalid_random_generator(selection):
    with pytest.raises(TypeError, match="random.Random"):
        selection(
            make_population([1, 2, 3, 4]),
            make_config(),
            None,
        )


def test_tournament_rejects_population_smaller_than_tournament():
    population = make_population([1, 2])

    with pytest.raises(ValueError):
        tournament_selection(
            population,
            make_config(),
            random.Random(42),
        )

@pytest.mark.parametrize("maximize", [False, True])
def test_roulette_handles_extreme_fitness_without_overflow(maximize):
    population = make_population([-1e308, 0.0, 1e308])
    config = make_config(maximize=maximize)

    for seed in range(20):
        selected = roulette_selection(
            population,
            config,
            random.Random(seed),
        )
        assert selected in population
        assert selected.fitness in (-1e308, 0.0, 1e308)


@pytest.mark.parametrize("fitness", [1e308, -1e308])
def test_roulette_handles_equal_extreme_fitness(fitness):
    population = make_population([fitness] * 4)
    config = make_config()

    selected = roulette_selection(
        population,
        config,
        random.Random(42),
    )

    assert selected in population
    assert selected.fitness == fitness
