import math
import pytest

from core.algorithms.evolutionary.genetic_algorithm import (
    GeneticAlgorithm,
    genetic_algorithm,
)
from core.algorithms.evolutionary.interfaces import (
    EvolutionConfig,
    Individual,
)


def make_config(**overrides):
    values = {
        "lower_bounds": (-5.0, -5.0),
        "upper_bounds": (5.0, 5.0),
        "population_size": 10,
        "generations": 20,
        "seed": 42,
    }
    values.update(overrides)
    return EvolutionConfig(**values)


def sphere(genome):
    return sum(value ** 2 for value in genome)


def test_genetic_algorithm_returns_evolution_result():
    result = genetic_algorithm(sphere, make_config())

    assert isinstance(result.best_individual, Individual)
    assert result.best_individual.fitness is not None
    assert len(result.population) == 10
    assert result.algorithm == "genetic_algorithm"


def test_initial_population_has_correct_size():
    algorithm = GeneticAlgorithm(make_config(), sphere)

    population = algorithm._initialize_population()

    assert len(population) == 10
    assert all(item.fitness is not None for item in population)


def test_initial_genomes_respect_bounds():
    result = genetic_algorithm(sphere, make_config())

    for individual in result.population:
        for value in individual.genome:
            assert -5.0 <= value <= 5.0


def test_fitness_evaluation_count_without_elitism():
    config = make_config(
        population_size=6,
        generations=3,
        elitism=0,
    )

    result = genetic_algorithm(sphere, config)

    assert result.evaluations == 6 + (3 * 6)


def test_fitness_evaluation_count_with_elitism():
    config = make_config(
        population_size=6,
        generations=3,
        elitism=2,
    )

    result = genetic_algorithm(sphere, config)

    assert result.evaluations == 6 + (3 * 4)


def test_generation_history_starts_at_zero():
    result = genetic_algorithm(sphere, make_config())

    assert result.history[0].generation == 0


def test_generation_history_is_ordered():
    result = genetic_algorithm(sphere, make_config())

    generations = [item.generation for item in result.history]

    assert generations == sorted(set(generations))


def test_generation_statistics_have_correct_direction():
    result = genetic_algorithm(sphere, make_config())

    for stats in result.history:
        assert (
            stats.best_fitness
            <= stats.average_fitness
            <= stats.worst_fitness
        )


def test_minimization_best_fitness_never_worsens():
    result = genetic_algorithm(sphere, make_config())

    best_values = [
        item.best_fitness for item in result.history
    ]

    assert all(
        current <= previous
        for previous, current in zip(best_values, best_values[1:])
    )


def test_maximization():
    config = make_config(
        lower_bounds=(-5.0,),
        upper_bounds=(5.0,),
        maximize=True,
        generations=5,
    )

    result = genetic_algorithm(
        lambda genome: genome[0],
        config,
    )

    assert result.best_individual.fitness <= 5.0
    assert result.history[-1].maximize is True


def test_odd_population_size():
    config = make_config(population_size=7, generations=3)

    result = genetic_algorithm(sphere, config)

    assert len(result.population) == 7


def test_single_dimension_genome():
    config = make_config(
        lower_bounds=(-2.0,),
        upper_bounds=(2.0,),
        generations=5,
    )

    result = genetic_algorithm(sphere, config)

    assert len(result.best_individual.genome) == 1


def test_target_fitness_stops_early():
    config = make_config(
        lower_bounds=(0.0,),
        upper_bounds=(0.0,),
        target_fitness=0.0,
        generations=20,
    )

    result = genetic_algorithm(sphere, config)

    assert result.converged is True
    assert result.generations_completed == 0
    assert result.evaluations == 10


def test_patience_stops_without_improvement():
    config = make_config(
        lower_bounds=(1.0,),
        upper_bounds=(1.0,),
        population_size=6,
        generations=20,
        elitism=1,
        patience=2,
    )

    result = genetic_algorithm(sphere, config)

    assert result.converged is True
    assert result.generations_completed == 2
    assert result.best_individual.fitness == 1.0


def test_generation_limit_stops_algorithm():
    config = make_config(
        population_size=6,
        generations=4,
        elitism=1,
    )

    result = genetic_algorithm(sphere, config)

    assert result.generations_completed == 4
    assert len(result.history) == 5


def test_seed_makes_runs_reproducible():
    config = make_config()

    first = genetic_algorithm(sphere, config)
    second = genetic_algorithm(sphere, config)

    assert first.population == second.population
    assert first.best_individual == second.best_individual
    assert first.history == second.history


def test_run_resets_random_state_and_evaluations():
    algorithm = GeneticAlgorithm(make_config(), sphere)

    first = algorithm.run()
    second = algorithm.run()

    assert first.population == second.population
    assert first.evaluations == second.evaluations


def test_roulette_selection_and_uniform_crossover():
    config = make_config(
        selection_method="roulette",
        crossover_method="uniform",
    )

    result = genetic_algorithm(sphere, config)

    assert len(result.population) == config.population_size


def test_random_reset_mutation():
    config = make_config(
        mutation_method="random_reset",
    )

    result = genetic_algorithm(sphere, config)

    assert all(
        -5.0 <= value <= 5.0
        for item in result.population
        for value in item.genome
    )


def test_zero_crossover_rate():
    config = make_config(crossover_rate=0.0)

    result = genetic_algorithm(sphere, config)

    assert len(result.population) == config.population_size


def test_zero_mutation_rate():
    config = make_config(mutation_rate=0.0)

    result = genetic_algorithm(sphere, config)

    assert len(result.population) == config.population_size


def test_invalid_config_type():
    with pytest.raises(TypeError):
        GeneticAlgorithm(None, sphere)


def test_non_callable_fitness_function():
    with pytest.raises(TypeError):
        GeneticAlgorithm(make_config(), None)


@pytest.mark.parametrize("invalid_fitness", [True, "invalid", None])
def test_invalid_fitness_result(invalid_fitness):
    algorithm = GeneticAlgorithm(
        make_config(),
        lambda genome: invalid_fitness,
    )

    with pytest.raises((TypeError, ValueError)):
        algorithm.run()


@pytest.mark.parametrize("invalid_fitness", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_fitness_result(invalid_fitness):
    algorithm = GeneticAlgorithm(
        make_config(),
        lambda genome: invalid_fitness,
    )

    with pytest.raises(ValueError):
        algorithm.run()


def test_fitness_function_receives_immutable_genome():
    received = []

    def fitness(genome):
        received.append(genome)
        return sphere(genome)

    genetic_algorithm(fitness, make_config())

    assert received
    assert all(isinstance(genome, tuple) for genome in received)


def test_elitism_preserves_best_individual():
    config = make_config(
        population_size=8,
        generations=1,
        elitism=1,
        mutation_rate=1.0,
        mutation_scale=100.0,
    )

    algorithm = GeneticAlgorithm(config, sphere)
    initial = algorithm._initialize_population()
    initial_best = algorithm._best(initial)

    next_population = algorithm._next_generation(initial)

    assert initial_best in next_population


def test_best_so_far_is_not_worse_than_final_population_best():
    result = genetic_algorithm(sphere, make_config())

    assert (
        result.best_individual.fitness
        <= min(item.fitness for item in result.population)
    )


def test_evaluation_count_matches_final_history():
    result = genetic_algorithm(sphere, make_config())

    assert result.evaluations == result.history[-1].evaluations


def test_all_final_population_members_are_evaluated():
    result = genetic_algorithm(sphere, make_config())

    assert all(
        item.fitness is not None
        for item in result.population
    )

def test_statistics_handle_extreme_equal_fitness():
    config = make_config(
        lower_bounds=(0.0,),
        upper_bounds=(1.0,),
        population_size=4,
        generations=1,
        elitism=1,
    )

    result = genetic_algorithm(
        lambda genome: 1e308,
        config,
    )

    assert result.evaluations == 7

    for stats in result.history:
        assert stats.best_fitness == 1e308
        assert stats.average_fitness == 1e308
        assert stats.worst_fitness == 1e308
        assert math.isfinite(stats.average_fitness)


def test_statistics_handle_mixed_extreme_fitness():
    config = make_config(
        lower_bounds=(0.0,),
        upper_bounds=(1.0,),
        population_size=10,
        generations=2,
    )

    def extreme_fitness(genome):
        return 1e308 if genome[0] >= 0.5 else -1e308

    result = genetic_algorithm(extreme_fitness, config)

    for stats in result.history:
        assert math.isfinite(stats.average_fitness)
        assert (
            stats.best_fitness
            <= stats.average_fitness
            <= stats.worst_fitness
        )
