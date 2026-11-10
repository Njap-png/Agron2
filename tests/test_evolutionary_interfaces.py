import math

import pytest

from core.algorithms.evolutionary.interfaces import (
    EvolutionConfig,
    EvolutionResult,
    GenerationStats,
    Individual,
)


def make_config(**overrides):
    values = {
        "lower_bounds": [-10, -5],
        "upper_bounds": [10, 5],
    }
    values.update(overrides)
    return EvolutionConfig(**values)


def make_stats(**overrides):
    values = {
        "generation": 0,
        "best_fitness": 1.0,
        "average_fitness": 3.0,
        "worst_fitness": 5.0,
        "evaluations": 10,
    }
    values.update(overrides)
    return GenerationStats(**values)


def make_result():
    best = Individual((1, 2), fitness=1.0)
    other = Individual((3, 4), fitness=5.0)

    return EvolutionResult(
        best_individual=best,
        population=[best, other],
        history=[make_stats()],
        generations_completed=0,
        evaluations=2,
        converged=False,
    )


# Individual tests

def test_individual_creation():
    individual = Individual([1, 2, 3])

    assert individual.genome == (1.0, 2.0, 3.0)
    assert individual.fitness is None


def test_individual_normalizes_integer_values():
    individual = Individual((1, 2), fitness=3)

    assert individual.genome == (1.0, 2.0)
    assert individual.fitness == 3.0


def test_individual_genome_is_immutable():
    individual = Individual([1, 2])

    assert isinstance(individual.genome, tuple)

    with pytest.raises(TypeError):
        individual.genome[0] = 5


def test_individual_rejects_empty_genome():
    with pytest.raises(ValueError, match="empty"):
        Individual([])


@pytest.mark.parametrize("genome", ["abc", b"abc", None, 123])
def test_individual_rejects_invalid_genome_container(genome):
    with pytest.raises(TypeError):
        Individual(genome)


@pytest.mark.parametrize("value", [True, False, "1", None])
def test_individual_rejects_non_numeric_genome_values(value):
    with pytest.raises(TypeError):
        Individual([value])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_individual_rejects_non_finite_genome_values(value):
    with pytest.raises(ValueError, match="finite"):
        Individual([value])


@pytest.mark.parametrize("fitness", [True, "1", None])
def test_individual_rejects_invalid_fitness(fitness):
    if fitness is None:
        assert Individual([1]).fitness is None
    else:
        with pytest.raises(TypeError):
            Individual([1], fitness=fitness)


@pytest.mark.parametrize("fitness", [math.nan, math.inf, -math.inf])
def test_individual_rejects_non_finite_fitness(fitness):
    with pytest.raises(ValueError, match="finite"):
        Individual([1], fitness=fitness)


def test_individual_is_frozen():
    individual = Individual([1, 2])

    with pytest.raises(AttributeError):
        individual.fitness = 5


# Configuration tests

def test_config_creation():
    config = make_config()

    assert config.population_size == 50
    assert config.generations == 100
    assert config.maximize is False
    assert config.genome_size == 2


def test_config_normalizes_bounds():
    config = make_config()

    assert config.lower_bounds == (-10.0, -5.0)
    assert config.upper_bounds == (10.0, 5.0)
    assert isinstance(config.lower_bounds, tuple)


def test_config_is_frozen():
    config = make_config()

    with pytest.raises(AttributeError):
        config.population_size = 20


def test_config_accepts_equal_bounds():
    config = make_config(
        lower_bounds=[2, 3],
        upper_bounds=[2, 3],
    )

    assert config.lower_bounds == config.upper_bounds


def test_config_rejects_mismatched_bounds():
    with pytest.raises(ValueError, match="equal dimensions"):
        make_config(upper_bounds=[10])


def test_config_rejects_reversed_bounds():
    with pytest.raises(ValueError, match="exceeds"):
        make_config(
            lower_bounds=[5, -5],
            upper_bounds=[1, 5],
        )


@pytest.mark.parametrize("bounds", [[], (), "invalid", None, 123])
def test_config_rejects_invalid_bounds(bounds):
    with pytest.raises((TypeError, ValueError)):
        make_config(lower_bounds=bounds)


@pytest.mark.parametrize("value", [True, "1", None])
def test_config_rejects_non_numeric_bounds(value):
    with pytest.raises(TypeError):
        make_config(lower_bounds=[value, -5])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_config_rejects_non_finite_bounds(value):
    with pytest.raises(ValueError, match="finite"):
        make_config(lower_bounds=[value, -5])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("population_size", 0),
        ("population_size", 1),
        ("generations", 0),
        ("tournament_size", 0),
        ("elitism", -1),
    ],
)
def test_config_rejects_invalid_counts(field, value):
    with pytest.raises(ValueError):
        make_config(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("population_size", True),
        ("generations", 1.5),
        ("tournament_size", False),
        ("elitism", 1.5),
    ],
)
def test_config_rejects_non_integer_counts(field, value):
    with pytest.raises(TypeError):
        make_config(**{field: value})


def test_config_rejects_tournament_larger_than_population():
    with pytest.raises(ValueError, match="tournament_size"):
        make_config(population_size=4, tournament_size=5)


def test_config_rejects_elitism_equal_to_population():
    with pytest.raises(ValueError, match="elitism"):
        make_config(population_size=4, elitism=4)


@pytest.mark.parametrize("value", [-0.1, 1.1, math.inf, math.nan])
def test_config_rejects_invalid_probabilities(value):
    with pytest.raises(ValueError):
        make_config(mutation_rate=value)


@pytest.mark.parametrize("value", [True, "0.5", None])
def test_config_rejects_non_numeric_probabilities(value):
    with pytest.raises(TypeError):
        make_config(crossover_rate=value)


def test_config_rejects_negative_mutation_scale():
    with pytest.raises(ValueError, match="mutation_scale"):
        make_config(mutation_scale=-0.1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("selection_method", "invalid"),
        ("crossover_method", "invalid"),
        ("mutation_method", "invalid"),
    ],
)
def test_config_rejects_unknown_operators(field, value):
    with pytest.raises(ValueError):
        make_config(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("selection_method", "roulette"),
        ("crossover_method", "uniform"),
        ("mutation_method", "random_reset"),
    ],
)
def test_config_accepts_supported_operators(field, value):
    config = make_config(**{field: value})

    assert getattr(config, field) == value


def test_config_rejects_boolean_seed():
    with pytest.raises(TypeError):
        make_config(seed=True)


def test_config_accepts_zero_seed():
    assert make_config(seed=0).seed == 0


def test_config_rejects_negative_seed():
    with pytest.raises(ValueError):
        make_config(seed=-1)


def test_config_rejects_invalid_target_fitness():
    with pytest.raises(ValueError):
        make_config(target_fitness=math.inf)


def test_config_rejects_invalid_patience():
    with pytest.raises(ValueError):
        make_config(patience=0)


def test_config_accepts_all_supported_settings():
    config = make_config(
        population_size=20,
        generations=50,
        maximize=True,
        selection_method="roulette",
        crossover_method="uniform",
        mutation_method="random_reset",
        crossover_rate=1.0,
        mutation_rate=0.0,
        mutation_scale=0.5,
        elitism=2,
        tournament_size=4,
        seed=42,
        target_fitness=0.01,
        patience=10,
    )

    assert config.maximize
    assert config.seed == 42
    assert config.target_fitness == 0.01
    assert config.patience == 10


# Generation statistics tests

def test_generation_stats_creation():
    stats = make_stats()

    assert stats.best_fitness == 1.0
    assert stats.average_fitness == 3.0
    assert stats.worst_fitness == 5.0


def test_generation_stats_accepts_maximization():
    stats = make_stats(
        best_fitness=5,
        average_fitness=3,
        worst_fitness=1,
        maximize=True,
    )

    assert stats.maximize


@pytest.mark.parametrize(
    "values",
    [
        (1, 3, 5),
        (1, 1, 1),
        (-5, -3, -1),
    ],
)
def test_generation_stats_accepts_minimization_order(values):
    stats = make_stats(
        best_fitness=values[0],
        average_fitness=values[1],
        worst_fitness=values[2],
    )

    assert stats.best_fitness == values[0]


def test_generation_stats_rejects_wrong_minimization_order():
    with pytest.raises(ValueError, match="optimization direction"):
        make_stats(
            best_fitness=5,
            average_fitness=3,
            worst_fitness=1,
        )


def test_generation_stats_rejects_wrong_maximization_order():
    with pytest.raises(ValueError, match="optimization direction"):
        make_stats(
            best_fitness=1,
            average_fitness=3,
            worst_fitness=5,
            maximize=True,
        )


def test_generation_stats_rejects_invalid_generation():
    with pytest.raises(ValueError):
        make_stats(generation=-1)


def test_generation_stats_rejects_invalid_evaluations():
    with pytest.raises(ValueError):
        make_stats(evaluations=0)


def test_generation_stats_rejects_non_boolean_maximize():
    with pytest.raises(TypeError):
        make_stats(maximize=1)


def test_generation_stats_is_frozen():
    stats = make_stats()

    with pytest.raises(AttributeError):
        stats.generation = 2


# Result tests

def test_evolution_result_creation():
    result = make_result()

    assert result.best_individual.fitness == 1.0
    assert len(result.population) == 2
    assert len(result.history) == 1
    assert result.evaluations == 2


def test_evolution_result_normalizes_collections():
    result = make_result()

    assert isinstance(result.population, tuple)
    assert isinstance(result.history, tuple)


def test_evolution_result_is_frozen():
    result = make_result()

    with pytest.raises(AttributeError):
        result.evaluations = 10


def test_evolution_result_rejects_unevaluated_best_individual():
    with pytest.raises(ValueError, match="evaluated fitness"):
        EvolutionResult(
            best_individual=Individual([1]),
            population=[Individual([1], fitness=1)],
            history=[],
            generations_completed=0,
            evaluations=1,
            converged=False,
        )


def test_evolution_result_rejects_empty_population():
    with pytest.raises(ValueError, match="empty"):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=[],
            history=[],
            generations_completed=0,
            evaluations=0,
            converged=False,
        )


def test_evolution_result_rejects_unevaluated_population_member():
    with pytest.raises(ValueError, match="evaluated"):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=[Individual([1])],
            history=[],
            generations_completed=0,
            evaluations=1,
            converged=False,
        )


def test_evolution_result_rejects_invalid_population_entry():
    with pytest.raises(TypeError):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=["invalid"],
            history=[],
            generations_completed=0,
            evaluations=1,
            converged=False,
        )


def test_evolution_result_rejects_invalid_history_entry():
    with pytest.raises(TypeError):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=[Individual([1], fitness=1)],
            history=["invalid"],
            generations_completed=0,
            evaluations=1,
            converged=False,
        )


def test_evolution_result_rejects_non_increasing_history():
    stats = make_stats()

    with pytest.raises(ValueError, match="increasing"):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=[Individual([1], fitness=1)],
            history=[stats, stats],
            generations_completed=0,
            evaluations=1,
            converged=False,
        )


def test_evolution_result_rejects_history_beyond_completed_generation():
    with pytest.raises(ValueError, match="beyond"):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=[Individual([1], fitness=1)],
            history=[make_stats(generation=2)],
            generations_completed=1,
            evaluations=1,
            converged=False,
        )


def test_evolution_result_rejects_invalid_generation_count():
    with pytest.raises(ValueError):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=[Individual([1], fitness=1)],
            history=[],
            generations_completed=-1,
            evaluations=1,
            converged=False,
        )


def test_evolution_result_rejects_non_boolean_converged():
    with pytest.raises(TypeError):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=[Individual([1], fitness=1)],
            history=[],
            generations_completed=0,
            evaluations=1,
            converged=1,
        )


def test_evolution_result_rejects_empty_algorithm_name():
    with pytest.raises(ValueError):
        EvolutionResult(
            best_individual=Individual([1], fitness=1),
            population=[Individual([1], fitness=1)],
            history=[],
            generations_completed=0,
            evaluations=1,
            converged=False,
            algorithm=" ",
        )
