from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from math import fsum
from numbers import Real

from .crossover import single_point_crossover, uniform_crossover
from .interfaces import (
    EvolutionConfig,
    EvolutionResult,
    GenerationStats,
    Individual,
)
from .mutation import gaussian_mutation, random_reset_mutation
from .selection import roulette_selection, tournament_selection


FitnessFunction = Callable[[tuple[float, ...]], Real]


class GeneticAlgorithm:
    """Bounded numerical genetic algorithm with configurable operators."""

    def __init__(
        self,
        config: EvolutionConfig,
        fitness_function: FitnessFunction,
    ) -> None:
        if not isinstance(config, EvolutionConfig):
            raise TypeError("config must be an EvolutionConfig.")

        if not callable(fitness_function):
            raise TypeError("fitness_function must be callable.")

        self.config = config
        self.fitness_function = fitness_function
        self.rng = random.Random(config.seed)
        self.evaluations = 0

    def _evaluate(self, individual: Individual) -> Individual:
        """Evaluate one individual and return a scored copy."""

        fitness = self.fitness_function(individual.genome)

        if isinstance(fitness, bool) or not isinstance(fitness, Real):
            raise TypeError(
                "fitness_function must return a real number."
            )

        return Individual(
            genome=individual.genome,
            fitness=fitness,
        )

    def _evaluate_population(
        self,
        population: Sequence[Individual],
    ) -> tuple[Individual, ...]:
        evaluated = []

        for individual in population:
            evaluated.append(self._evaluate(individual))
            self.evaluations += 1

        return tuple(evaluated)

    def _best(
        self,
        population: Sequence[Individual],
    ) -> Individual:
        if self.config.maximize:
            return max(population, key=lambda item: item.fitness)

        return min(population, key=lambda item: item.fitness)

    def _worst(
        self,
        population: Sequence[Individual],
    ) -> Individual:
        if self.config.maximize:
            return min(population, key=lambda item: item.fitness)

        return max(population, key=lambda item: item.fitness)

    def _stats(
        self,
        population: Sequence[Individual],
        generation: int,
    ) -> GenerationStats:
        fitness_values = [item.fitness for item in population]

        scale = max(abs(value) for value in fitness_values)

        if scale == 0.0:
            average_fitness = 0.0
        else:
            normalized_mean = fsum(
                value / scale / len(fitness_values)
                for value in fitness_values
            )
            average_fitness = normalized_mean * scale

        average_fitness = min(
            max(average_fitness, min(fitness_values)),
            max(fitness_values),
        )

        return GenerationStats(
            generation=generation,
            best_fitness=self._best(population).fitness,
            average_fitness=average_fitness,
            worst_fitness=self._worst(population).fitness,
            evaluations=self.evaluations,
            maximize=self.config.maximize,
        )

    def _target_reached(self, individual: Individual) -> bool:
        target = self.config.target_fitness

        if target is None:
            return False

        if self.config.maximize:
            return individual.fitness >= target

        return individual.fitness <= target

    def _select(self, population: Sequence[Individual]) -> Individual:
        if self.config.selection_method == "tournament":
            return tournament_selection(
                population,
                self.config,
                self.rng,
            )

        return roulette_selection(
            population,
            self.config,
            self.rng,
        )

    def _crossover(
        self,
        parent_a: Individual,
        parent_b: Individual,
    ) -> tuple[Individual, Individual]:
        if self.config.crossover_method == "single_point":
            return single_point_crossover(
                parent_a,
                parent_b,
                self.config,
                self.rng,
            )

        return uniform_crossover(
            parent_a,
            parent_b,
            self.config,
            self.rng,
        )

    def _mutate(self, individual: Individual) -> Individual:
        if self.config.mutation_method == "random_reset":
            return random_reset_mutation(
                individual,
                self.config,
                self.rng,
            )

        return gaussian_mutation(
            individual,
            self.config,
            self.rng,
        )

    def _initialize_population(self) -> tuple[Individual, ...]:
        population = []

        for _ in range(self.config.population_size):
            genome = tuple(
                self.rng.uniform(lower, upper)
                for lower, upper in zip(
                    self.config.lower_bounds,
                    self.config.upper_bounds,
                )
            )
            population.append(Individual(genome))

        return self._evaluate_population(population)

    def _next_generation(
        self,
        population: Sequence[Individual],
    ) -> tuple[Individual, ...]:
        ranked = sorted(
            population,
            key=lambda item: item.fitness,
            reverse=self.config.maximize,
        )

        next_population = list(ranked[: self.config.elitism])

        while len(next_population) < self.config.population_size:
            parent_a = self._select(population)
            parent_b = self._select(population)

            if self.rng.random() < self.config.crossover_rate:
                child_a, child_b = self._crossover(
                    parent_a,
                    parent_b,
                )
            else:
                child_a = Individual(parent_a.genome)
                child_b = Individual(parent_b.genome)

            for child in (child_a, child_b):
                if len(next_population) >= self.config.population_size:
                    break

                next_population.append(
                    self._mutate(child)
                )

        offspring = next_population[self.config.elitism :]

        evaluated_offspring = self._evaluate_population(offspring)

        return tuple(
            next_population[: self.config.elitism]
        ) + evaluated_offspring

    def run(self) -> EvolutionResult:
        """Execute the configured genetic algorithm."""

        self.evaluations = 0
        self.rng = random.Random(self.config.seed)

        population = self._initialize_population()
        best_ever = self._best(population)

        history = [self._stats(population, generation=0)]
        generations_completed = 0
        generations_without_improvement = 0
        converged = self._target_reached(best_ever)

        for generation in range(1, self.config.generations + 1):
            if converged:
                break

            previous_best = best_ever

            population = self._next_generation(population)
            current_best = self._best(population)

            generations_completed = generation

            improved = (
                current_best.fitness > previous_best.fitness
                if self.config.maximize
                else current_best.fitness < previous_best.fitness
            )

            if improved:
                best_ever = current_best
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1

            history.append(
                self._stats(population, generation)
            )

            if self._target_reached(best_ever):
                converged = True
                break

            if (
                self.config.patience is not None
                and generations_without_improvement
                >= self.config.patience
            ):
                converged = True
                break

        return EvolutionResult(
            best_individual=best_ever,
            population=population,
            history=tuple(history),
            generations_completed=generations_completed,
            evaluations=self.evaluations,
            converged=converged,
        )


def genetic_algorithm(
    fitness_function: FitnessFunction,
    config: EvolutionConfig,
) -> EvolutionResult:
    """Convenience function for running a genetic algorithm."""

    return GeneticAlgorithm(
        config=config,
        fitness_function=fitness_function,
    ).run()
