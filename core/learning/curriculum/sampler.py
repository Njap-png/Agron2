"""Curriculum-based sampling for progressively harder training examples."""

from collections.abc import Iterator, Mapping
from math import ceil
from numbers import Integral, Real
from typing import Any

import torch
from torch.utils.data import Sampler


class CurriculumSampler(Sampler[int]):
    """Sample examples from an increasingly broad difficulty range."""

    def __init__(
        self,
        difficulty_scores: Any,
        start_fraction: float = 0.25,
        warmup_epochs: int = 10,
        seed: int = 42,
    ) -> None:
        if isinstance(start_fraction, bool) or not isinstance(
            start_fraction, Real
        ):
            raise TypeError("start_fraction must be a real number.")
        if not 0.0 < start_fraction <= 1.0:
            raise ValueError("start_fraction must be in the range (0, 1].")

        if isinstance(warmup_epochs, bool) or not isinstance(
            warmup_epochs, Integral
        ):
            raise TypeError("warmup_epochs must be a positive integer.")
        if warmup_epochs <= 0:
            raise ValueError("warmup_epochs must be positive.")

        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("seed must be a non-negative integer.")
        if seed < 0:
            raise ValueError("seed cannot be negative.")

        try:
            scores = torch.as_tensor(difficulty_scores)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                "Difficulty scores must be convertible to a numerical tensor."
            ) from error

        if scores.dtype == torch.bool or scores.is_complex():
            raise TypeError("Difficulty scores must be real numerical values.")

        if scores.ndim != 1:
            raise ValueError("Difficulty scores must be one-dimensional.")

        if scores.numel() == 0:
            raise ValueError("At least one difficulty score is required.")

        scores = scores.to(dtype=torch.float64, device="cpu")

        if not torch.isfinite(scores).all().item():
            raise ValueError("Difficulty scores must all be finite.")

        self.difficulty_scores = scores.clone()
        self.start_fraction = float(start_fraction)
        self.warmup_epochs = int(warmup_epochs)
        self.seed = int(seed)
        self.epoch = 0

        # Stable sorting preserves original order when scores are tied.
        self._sorted_indices = torch.argsort(scores, stable=True)

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch used to determine eligible examples."""
        if isinstance(epoch, bool) or not isinstance(epoch, Integral):
            raise TypeError("epoch must be a non-negative integer.")
        if epoch < 0:
            raise ValueError("epoch cannot be negative.")

        self.epoch = int(epoch)

    def _eligible_count(self) -> int:
        total = len(self.difficulty_scores)
        initial_count = max(1, ceil(total * self.start_fraction))

        if self.warmup_epochs == 1 or self.epoch >= self.warmup_epochs - 1:
            return total

        progress = self.epoch / (self.warmup_epochs - 1)
        additional_count = ceil(
            (total - initial_count) * progress
        )

        return min(total, initial_count + additional_count)

    def __iter__(self) -> Iterator[int]:
        """Return a reproducibly shuffled set of eligible dataset indices."""
        count = self._eligible_count()
        eligible = self._sorted_indices[:count]

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + self.epoch)

        permutation = torch.randperm(
            count,
            generator=generator,
        )

        indices = eligible[permutation].tolist()
        return iter(indices)

    def __len__(self) -> int:
        """Return the number of examples eligible in the current epoch."""
        return self._eligible_count()

    def state_dict(self) -> dict[str, Any]:
        """Return the sampler state needed to resume its progress."""
        return {
            "difficulty_scores": self.difficulty_scores.tolist(),
            "start_fraction": self.start_fraction,
            "warmup_epochs": self.warmup_epochs,
            "seed": self.seed,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore state after verifying that the sampler configuration matches."""
        if not isinstance(state, Mapping):
            raise TypeError("Sampler state must be a mapping.")

        required_keys = {
            "difficulty_scores",
            "start_fraction",
            "warmup_epochs",
            "seed",
            "epoch",
        }

        if set(state.keys()) != required_keys:
            raise ValueError("Sampler state contains missing or unexpected keys.")

        if state["difficulty_scores"] != self.difficulty_scores.tolist():
            raise ValueError("Difficulty scores do not match the saved state.")

        if state["start_fraction"] != self.start_fraction:
            raise ValueError("start_fraction does not match the saved state.")

        if state["warmup_epochs"] != self.warmup_epochs:
            raise ValueError("warmup_epochs does not match the saved state.")

        if state["seed"] != self.seed:
            raise ValueError("seed does not match the saved state.")

        self.set_epoch(state["epoch"])
