"""Bayesian optimization engine."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .acquisition import (
    expected_improvement,
    lower_confidence_bound,
    upper_confidence_bound,
)
from .gaussian_process import GaussianProcess
from .interfaces import (
    BayesianOptimizationConfig,
    Observation,
    OptimizationResult,
    SearchSpace,
)


class BayesianOptimizer:
    """Optimize an objective function using Gaussian Process regression."""

    def __init__(
        self,
        search_space: SearchSpace,
        config: BayesianOptimizationConfig | None = None,
    ) -> None:
        if not isinstance(search_space, SearchSpace):
            raise TypeError("search_space must be a SearchSpace.")

        if config is not None and not isinstance(
            config, BayesianOptimizationConfig
        ):
            raise TypeError("config must be a BayesianOptimizationConfig.")

        self.search_space = search_space
        self.config = config or BayesianOptimizationConfig()

        finite_capacity = 1

        for parameter in search_space.parameters:
            if parameter.kind == "continuous":
                finite_capacity = None
                break

            if parameter.kind == "integer":
                finite_capacity *= (
                    parameter.upper - parameter.lower + 1
                )
            else:
                finite_capacity *= len(parameter.choices)

        if (
            finite_capacity is not None
            and self.config.n_initial_points > finite_capacity
        ):
            raise ValueError(
                "n_initial_points exceeds the number of unique candidates "
                f"in this finite search space ({finite_capacity})."
            )

    def _sample_candidate(
        self,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Generate one random candidate inside the search space."""
        candidate: dict[str, Any] = {}

        for parameter in self.search_space.parameters:
            if parameter.kind == "continuous":
                candidate[parameter.name] = float(
                    rng.uniform(parameter.lower, parameter.upper)
                )

            elif parameter.kind == "integer":
                candidate[parameter.name] = int(
                    rng.integers(
                        parameter.lower,
                        parameter.upper + 1,
                    )
                )

            else:
                index = int(rng.integers(0, len(parameter.choices)))
                candidate[parameter.name] = parameter.choices[index]

        return candidate

    def _candidate_key(
        self,
        candidate: dict[str, Any],
    ) -> tuple[object, ...]:
        """Create a stable key for candidate duplicate detection."""
        return tuple(
            candidate[name] for name in self.search_space.names
        )

    def _encode_candidate(
        self,
        candidate: dict[str, Any],
    ) -> np.ndarray:
        """Encode mixed search-space parameters as numeric features."""
        self.search_space.validate_candidate(candidate)
        encoded: list[float] = []

        for parameter in self.search_space.parameters:
            value = candidate[parameter.name]

            if parameter.kind in ("continuous", "integer"):
                normalized = (
                    float(value) - parameter.lower
                ) / (parameter.upper - parameter.lower)

                encoded.append(float(normalized))

            else:
                encoded.extend(
                    1.0 if value == choice else 0.0
                    for choice in parameter.choices
                )

        return np.asarray(encoded, dtype=np.float64)

    def _generate_initial_observations(
        self,
        objective: Callable[[dict[str, Any]], float],
        rng: np.random.Generator,
    ) -> list[Observation]:
        """Evaluate unique random candidates for initial GP training."""
        observations: list[Observation] = []
        seen: set[tuple[object, ...]] = set()

        max_attempts = max(
            100,
            self.config.n_initial_points * 20,
        )

        for _ in range(max_attempts):
            if len(observations) >= self.config.n_initial_points:
                break

            candidate = self._sample_candidate(rng)
            key = self._candidate_key(candidate)

            if key in seen:
                continue

            seen.add(key)
            value = objective(dict(candidate))

            observations.append(
                Observation(candidate=candidate, value=value)
            )

        if len(observations) != self.config.n_initial_points:
            raise RuntimeError(
                "Unable to generate the requested number of unique initial "
                f"candidates: requested {self.config.n_initial_points}, "
                f"generated {len(observations)} after {max_attempts} attempts."
            )

        return observations

    def _generate_candidate_pool(
        self,
        rng: np.random.Generator,
        seen: set[tuple[object, ...]],
    ) -> list[dict[str, Any]]:
        """Generate previously unevaluated candidate configurations."""
        candidates: list[dict[str, Any]] = []
        pool_seen: set[tuple[object, ...]] = set()

        max_attempts = max(
            self.config.candidate_pool_size * 10,
            100,
        )

        for _ in range(max_attempts):
            if len(candidates) >= self.config.candidate_pool_size:
                break

            candidate = self._sample_candidate(rng)
            key = self._candidate_key(candidate)

            if key in seen or key in pool_seen:
                continue

            pool_seen.add(key)
            candidates.append(candidate)

        return candidates

    def _select_candidate(
        self,
        candidates: list[dict[str, Any]],
        observations: list[Observation],
        maximize: bool,
    ) -> dict[str, Any]:
        """Select the candidate with the strongest acquisition score."""
        features = np.stack(
            [self._encode_candidate(item) for item in candidates]
        )

        training_features = np.stack(
            [
                self._encode_candidate(dict(item.candidate))
                for item in observations
            ]
        )

        training_values = np.asarray(
            [item.value for item in observations],
            dtype=np.float64,
        )

        gaussian_process = GaussianProcess(
            length_scale=self.config.length_scale,
            noise=self.config.noise,
        )
        gaussian_process.fit(training_features, training_values)

        means, standard_deviations = gaussian_process.predict(features)

        best_value = (
            max(training_values)
            if maximize
            else min(training_values)
        )

        if self.config.acquisition == "ei":
            scores = expected_improvement(
                means,
                standard_deviations,
                best_value=best_value,
                exploration=self.config.exploration,
                maximize=maximize,
            )

        else:
            if self.config.acquisition == "ucb":
                scores = upper_confidence_bound(
                    means,
                    standard_deviations,
                    beta=self.config.beta,
                )
            else:
                scores = lower_confidence_bound(
                    means,
                    standard_deviations,
                    beta=self.config.beta,
                )

        best_index = int(
            np.argmax(scores) if maximize else np.argmin(scores)
        )
        return candidates[best_index]

    def optimize(
        self,
        objective: Callable[[dict[str, Any]], float],
    ) -> OptimizationResult:
        """Run Bayesian optimization and return the best observation.

        The objective receives a dictionary containing the original
        parameter names and values.
        """
        if not callable(objective):
            raise TypeError("objective must be callable.")

        rng = np.random.default_rng(self.config.seed)

        observations = self._generate_initial_observations(
            objective,
            rng,
        )

        if not observations:
            raise RuntimeError(
                "Bayesian optimization could not generate an initial candidate."
            )

        seen = {
            self._candidate_key(dict(item.candidate))
            for item in observations
        }

        def get_best() -> Observation:
            return (
                max(observations, key=lambda item: item.value)
                if self.config.maximize
                else min(observations, key=lambda item: item.value)
            )

        best_observation = get_best()
        iterations_completed = 0
        stale_iterations = 0
        converged = False

        for _ in range(self.config.n_iterations):
            candidates = self._generate_candidate_pool(rng, seen)

            if not candidates:
                converged = True
                break

            candidate = self._select_candidate(
                candidates,
                observations,
                self.config.maximize,
            )

            value = objective(dict(candidate))
            observation = Observation(
                candidate=candidate,
                value=value,
            )

            observations.append(observation)
            seen.add(self._candidate_key(candidate))
            iterations_completed += 1

            previous_best = best_observation.value
            current_best = get_best()

            if self.config.maximize:
                improvement = current_best.value - previous_best
            else:
                improvement = previous_best - current_best.value

            if improvement > self.config.min_improvement:
                stale_iterations = 0
                best_observation = current_best
            else:
                stale_iterations += 1

            if (
                self.config.patience is not None
                and stale_iterations >= self.config.patience
            ):
                converged = True
                break

        best_observation = get_best()

        return OptimizationResult(
            best_candidate=dict(best_observation.candidate),
            best_value=best_observation.value,
            observations=tuple(observations),
            iterations_completed=iterations_completed,
            converged=converged,
        )


__all__ = ["BayesianOptimizer"]
