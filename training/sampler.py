"""Resumable random batch sampler for Agron SFT training."""

import math
from typing import Iterator

import torch
from torch.utils.data import Sampler


class StatefulRandomBatchSampler(Sampler[list[int]]):
    """Generate deterministic shuffled batches with resumable progress."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        seed: int = 42,
    ) -> None:
        self._validate_integer(dataset_size, "dataset_size", minimum=1)
        self._validate_integer(batch_size, "batch_size", minimum=1)
        self._validate_integer(seed, "seed", minimum=0)

        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.seed = seed

        self.epoch = 0
        self.cursor = 0
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self.permutation = torch.randperm(
            dataset_size,
            generator=self.generator,
        ).tolist()

    @staticmethod
    def _validate_integer(
        value: int,
        name: str,
        minimum: int,
    ) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")

        if value < minimum:
            raise ValueError(
                f"{name} must be at least {minimum}."
            )

    @property
    def batches_per_epoch(self) -> int:
        return math.ceil(self.dataset_size / self.batch_size)

    @property
    def remaining_batches(self) -> int:
        remaining = self.dataset_size - self.cursor
        return math.ceil(remaining / self.batch_size)

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        while self.cursor < self.dataset_size:
            start = self.cursor
            end = min(start + self.batch_size, self.dataset_size)

            batch = self.permutation[start:end]
            self.cursor = end

            yield batch

    def start_next_epoch(self) -> None:
        """Advance to the next epoch and generate its permutation."""

        if self.cursor != self.dataset_size:
            raise RuntimeError(
                "Cannot start the next epoch before consuming "
                "the current epoch."
            )

        self.epoch += 1
        self.cursor = 0
        self.permutation = torch.randperm(
            self.dataset_size,
            generator=self.generator,
        ).tolist()

    def state_dict(self) -> dict:
        """Return all state required to resume the exact batch order."""

        return {
            "format_version": self.FORMAT_VERSION,
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "permutation": self.permutation.copy(),
            "generator_state": self.generator.get_state().clone(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Validate and restore a previously saved sampler state."""

        if not isinstance(state, dict):
            raise TypeError("Sampler state must be a dictionary.")

        required = {
            "format_version",
            "dataset_size",
            "batch_size",
            "seed",
            "epoch",
            "cursor",
            "permutation",
            "generator_state",
        }

        if set(state) != required:
            raise ValueError("Sampler state has missing or unexpected fields.")

        if state["format_version"] != self.FORMAT_VERSION:
            raise ValueError("Unsupported sampler state format.")

        for name in ("dataset_size", "batch_size", "seed"):
            if state[name] != getattr(self, name):
                raise ValueError(
                    f"Sampler {name} does not match the saved state."
                )

        self._validate_integer(state["epoch"], "epoch", minimum=0)
        self._validate_integer(state["cursor"], "cursor", minimum=0)

        if state["cursor"] > self.dataset_size:
            raise ValueError("Sampler cursor exceeds dataset size.")

        permutation = state["permutation"]

        if not isinstance(permutation, list):
            raise TypeError("Sampler permutation must be a list.")

        if len(permutation) != self.dataset_size:
            raise ValueError("Sampler permutation has an invalid length.")

        if any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in permutation
        ):
            raise TypeError("Sampler permutation must contain integers.")

        if sorted(permutation) != list(range(self.dataset_size)):
            raise ValueError("Sampler permutation is invalid.")

        generator_state = state["generator_state"]

        if not isinstance(generator_state, torch.Tensor):
            raise TypeError("Sampler generator state must be a tensor.")

        if generator_state.dtype != torch.uint8 or generator_state.ndim != 1:
            raise ValueError("Sampler generator state has an invalid format.")

        # Validate generator state on a temporary generator before changing
        # the current sampler.
        temporary_generator = torch.Generator()

        try:
            temporary_generator.set_state(generator_state.clone())
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                "Sampler generator state is invalid."
            ) from exc

        self.epoch = state["epoch"]
        self.cursor = state["cursor"]
        self.permutation = permutation.copy()
        self.generator.set_state(generator_state.clone())
