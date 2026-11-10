"""Randomized neural architecture search using Agron's architecture registry."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from itertools import islice
from numbers import Real

from torch import nn

from core.registry import ArchitectureRegistry, architecture_registry

from .interfaces import (
    ArchitectureCandidate,
    ArchitectureSearchConfig,
    ArchitectureSearchResult,
    ArchitectureSearchSpace,
    ArchitectureTrial,
)


ArchitectureEvaluator = Callable[
    [nn.Module, ArchitectureCandidate],
    Real,
]


class NeuralArchitectureSearch:
    """Evaluate registered neural architectures using randomized search.

    The evaluator is responsible for measuring each constructed model.
    This class does not train models or generate synthetic evaluation scores.
    """

    def __init__(
        self,
        registry: ArchitectureRegistry | None = None,
    ) -> None:
        if registry is not None and not isinstance(
            registry, ArchitectureRegistry
        ):
            raise TypeError("registry must be an ArchitectureRegistry.")

        self.registry = registry or architecture_registry

    @staticmethod
    def _sample_value(parameter, generator: random.Random) -> object:
        """Sample one value from a search parameter."""

        if parameter.kind == "continuous":
            return generator.uniform(parameter.lower, parameter.upper)

        if parameter.kind == "integer":
            return generator.randint(parameter.lower, parameter.upper)

        return generator.choice(parameter.choices)

    @classmethod
    def _sample_candidate(
        cls,
        space: ArchitectureSearchSpace,
        generator: random.Random,
    ) -> ArchitectureCandidate:
        """Create a validated candidate from one architecture search space."""

        sampled_values = {
            parameter.name: cls._sample_value(parameter, generator)
            for parameter in space.parameters
        }

        return ArchitectureCandidate(
            architecture=space.architecture,
            config=space.build_config(sampled_values),
        )

    @staticmethod
    def _candidate_key(candidate: ArchitectureCandidate) -> tuple[str, str]:
        """Create a stable comparison key for duplicate detection."""

        return (
            candidate.architecture,
            repr(sorted(candidate.config.items(), key=lambda item: item[0])),
        )

    def search(
        self,
        search_spaces: Sequence[ArchitectureSearchSpace],
        evaluator: ArchitectureEvaluator,
        config: ArchitectureSearchConfig | None = None,
    ) -> ArchitectureSearchResult:
        """Run randomized architecture search and return the best trial.

        Args:
            search_spaces: Search spaces for registered architectures.
            evaluator: Callback receiving a model and candidate and returning
                its measured objective score.
            config: Search limits, optimization direction, and random seed.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If search spaces are empty or contain invalid entries.
            KeyError: If a requested architecture is not registered.
            Exception: Evaluation and model-construction errors are propagated.
        """

        if not isinstance(search_spaces, Sequence) or isinstance(
            search_spaces, (str, bytes)
        ):
            raise TypeError("search_spaces must be a sequence.")

        spaces = tuple(search_spaces)

        if not spaces:
            raise ValueError("At least one architecture search space is required.")

        if any(
            not isinstance(space, ArchitectureSearchSpace)
            for space in spaces
        ):
            raise TypeError(
                "Every search space must be an ArchitectureSearchSpace."
            )

        if not callable(evaluator):
            raise TypeError("evaluator must be callable.")

        if config is None:
            config = ArchitectureSearchConfig()

        if not isinstance(config, ArchitectureSearchConfig):
            raise TypeError(
                "config must be an ArchitectureSearchConfig."
            )

        for space in spaces:
            if not self.registry.is_registered(space.architecture):
                raise KeyError(
                    f"Architecture '{space.architecture}' is not registered."
                )

        generator = random.Random(config.seed)
        trials: list[ArchitectureTrial] = []
        seen_candidates: set[tuple[str, str]] = set()

        # Limit duplicate sampling attempts when a finite search space is
        # exhausted before max_trials is reached.
        maximum_attempts = max(config.max_trials * 100, 100)
        attempts = 0

        while (
            len(trials) < config.max_trials
            and attempts < maximum_attempts
        ):
            attempts += 1
            space = generator.choice(spaces)
            candidate = self._sample_candidate(space, generator)
            candidate_key = self._candidate_key(candidate)

            if candidate_key in seen_candidates:
                continue

            seen_candidates.add(candidate_key)

            model = self.registry.build_model(
                candidate.architecture,
                dict(candidate.config),
            )

            score = evaluator(model, candidate)

            if isinstance(score, bool) or not isinstance(score, Real):
                raise TypeError(
                    "Evaluator must return a real numeric score."
                )

            trial = ArchitectureTrial(
                candidate=candidate,
                score=float(score),
                trial_index=len(trials),
            )
            trials.append(trial)

        if not trials:
            raise RuntimeError(
                "Search could not generate a unique architecture candidate."
            )

        best_trial = (
            max(trials, key=lambda trial: trial.score)
            if config.maximize
            else min(trials, key=lambda trial: trial.score)
        )

        return ArchitectureSearchResult(
            best_trial=best_trial,
            trials=tuple(trials),
            maximize=config.maximize,
            converged=False,
        )
