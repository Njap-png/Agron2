import random

import pytest

from core.algorithms.evolutionary.interfaces import (
    EvolutionConfig,
    Individual,
)
from core.algorithms.evolutionary.mutation import (
    gaussian_mutation,
    random_reset_mutation,
)


def make_config(**overrides):
    values = {
        "lower_bounds": [0, 0, 0, 0],
        "upper_bounds": [10, 10, 10, 10],
        "mutation_rate": 1.0,
        "mutation_scale": 2.0,
    }
    values.update(overrides)
    return EvolutionConfig(**values)


def make_individual():
    return Individual([5, 5, 5, 5], fitness=10)


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_returns_individual(mutation):
    result = mutation(
        make_individual(),
        make_config(),
        random.Random(42),
    )

    assert isinstance(result, Individual)


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_discards_old_fitness(mutation):
    result = mutation(
        make_individual(),
        make_config(),
        random.Random(42),
    )

    assert result.fitness is None


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_preserves_genome_dimensions(mutation):
    result = mutation(
        make_individual(),
        make_config(),
        random.Random(42),
    )

    assert len(result.genome) == 4


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_respects_bounds(mutation):
    config = make_config()

    result = mutation(
        make_individual(),
        config,
        random.Random(42),
    )

    for value, lower, upper in zip(
        result.genome,
        config.lower_bounds,
        config.upper_bounds,
    ):
        assert lower <= value <= upper


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_does_not_modify_parent(mutation):
    individual = make_individual()
    original_genome = individual.genome
    original_fitness = individual.fitness

    mutation(
        individual,
        make_config(),
        random.Random(42),
    )

    assert individual.genome == original_genome
    assert individual.fitness == original_fitness


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_is_reproducible(mutation):
    individual = make_individual()
    config = make_config()

    first = mutation(individual, config, random.Random(123))
    second = mutation(individual, config, random.Random(123))

    assert first == second


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_zero_mutation_rate_preserves_genome(mutation):
    individual = make_individual()

    result = mutation(
        individual,
        make_config(mutation_rate=0.0),
        random.Random(42),
    )

    assert result.genome == individual.genome
    assert result.fitness is None


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_full_mutation_rate_changes_genome(mutation):
    individual = make_individual()

    result = mutation(
        individual,
        make_config(mutation_rate=1.0),
        random.Random(42),
    )

    assert result.genome != individual.genome


def test_random_reset_stays_inside_bounds():
    individual = make_individual()
    config = make_config()

    result = random_reset_mutation(
        individual,
        config,
        random.Random(42),
    )

    assert all(0 <= value <= 10 for value in result.genome)


def test_gaussian_mutation_clamps_upper_bound():
    individual = Individual([9.9])
    config = make_config(
        lower_bounds=[0],
        upper_bounds=[10],
        mutation_rate=1.0,
        mutation_scale=1000,
    )

    result = gaussian_mutation(
        individual,
        config,
        random.Random(42),
    )

    assert result.genome[0] == 10.0


def test_gaussian_mutation_clamps_lower_bound():
    individual = Individual([0.1])
    config = make_config(
        lower_bounds=[0],
        upper_bounds=[10],
        mutation_rate=1.0,
        mutation_scale=1000,
    )

    result = gaussian_mutation(
        individual,
        config,
        random.Random(3),
    )

    assert result.genome[0] == 0.0


def test_random_reset_supports_fixed_bounds():
    individual = Individual([5])
    config = make_config(
        lower_bounds=[5],
        upper_bounds=[5],
        mutation_rate=1.0,
    )

    result = random_reset_mutation(
        individual,
        config,
        random.Random(42),
    )

    assert result.genome == (5.0,)


def test_gaussian_supports_zero_mutation_scale():
    individual = make_individual()

    result = gaussian_mutation(
        individual,
        make_config(mutation_scale=0.0),
        random.Random(42),
    )

    assert result.genome == individual.genome


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_rejects_invalid_individual(mutation):
    with pytest.raises(TypeError, match="individual"):
        mutation(
            "invalid",
            make_config(),
            random.Random(42),
        )


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_rejects_invalid_config(mutation):
    with pytest.raises(TypeError, match="config"):
        mutation(make_individual(), None, random.Random(42))


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_rejects_invalid_random_generator(mutation):
    with pytest.raises(TypeError, match="random.Random"):
        mutation(make_individual(), make_config(), None)


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_rejects_wrong_genome_dimensions(mutation):
    with pytest.raises(ValueError, match="dimensions"):
        mutation(
            Individual([1, 2]),
            make_config(),
            random.Random(42),
        )


@pytest.mark.parametrize(
    "mutation",
    [random_reset_mutation, gaussian_mutation],
)
def test_mutation_rejects_genome_outside_bounds(mutation):
    with pytest.raises(ValueError, match="outside"):
        mutation(
            Individual([1, 2, 3, 20]),
            make_config(),
            random.Random(42),
        )
