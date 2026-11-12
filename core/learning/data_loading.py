"""Reusable, memory-conscious PyTorch data-loading utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset


@dataclass(frozen=True)
class DataLoaderConfig:
    """Validated configuration for map-style and streaming datasets."""

    batch_size: int = 8
    shuffle: bool | None = None
    num_workers: int = 0
    pin_memory: bool = False
    drop_last: bool = False
    prefetch_factor: int | None = 2
    persistent_workers: bool = False
    timeout: float = 0
    seed: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, Integral)
        ):
            raise TypeError("batch_size must be a positive integer.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if self.shuffle is not None and not isinstance(self.shuffle, bool):
            raise TypeError("shuffle must be a boolean or None.")

        if (
            isinstance(self.num_workers, bool)
            or not isinstance(self.num_workers, Integral)
        ):
            raise TypeError("num_workers must be a non-negative integer.")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        for name in ("pin_memory", "drop_last", "persistent_workers"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")

        if self.prefetch_factor is not None:
            if (
                isinstance(self.prefetch_factor, bool)
                or not isinstance(self.prefetch_factor, Integral)
            ):
                raise TypeError("prefetch_factor must be a positive integer or None.")
            if self.prefetch_factor < 1:
                raise ValueError("prefetch_factor must be at least 1.")

        if self.num_workers == 0 and self.persistent_workers:
            raise ValueError(
                "persistent_workers requires num_workers greater than zero."
            )

        if isinstance(self.timeout, bool) or not isinstance(self.timeout, Real):
            raise TypeError("timeout must be a non-negative number.")
        if not math.isfinite(float(self.timeout)) or self.timeout < 0:
            raise ValueError("timeout must be finite and non-negative.")
        if self.num_workers == 0 and self.timeout != 0:
            raise ValueError("timeout must be zero when num_workers is zero.")

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
                raise TypeError("seed must be a non-negative integer or None.")
            if self.seed < 0:
                raise ValueError("seed cannot be negative.")


def create_data_loader(
    dataset: Dataset | IterableDataset,
    config: DataLoaderConfig | None = None,
    *,
    collate_fn: Callable | None = None,
) -> DataLoader:
    """Create a configured DataLoader for a map-style or streaming dataset.

    Map-style datasets shuffle by default. Iterable datasets do not shuffle
    automatically and must implement their own worker sharding when using
    multiple workers.

    Prefetching and persistent workers are configured only when workers
    are enabled. With num_workers=0, data loading stays in the main process,
    which is a safe default for Windows and small datasets.
    """

    if not isinstance(dataset, Dataset):
        raise TypeError(
            "dataset must be a torch.utils.data.Dataset or IterableDataset."
        )

    if config is None:
        config = DataLoaderConfig()
    elif not isinstance(config, DataLoaderConfig):
        raise TypeError("config must be a DataLoaderConfig or None.")

    is_iterable = isinstance(dataset, IterableDataset)

    if config.shuffle is None:
        shuffle = not is_iterable
    else:
        shuffle = config.shuffle

    if is_iterable and shuffle:
        raise ValueError(
            "IterableDataset sources cannot use DataLoader shuffling. "
            "Set shuffle=False or None and implement source-level shuffling "
            "if needed."
        )

    generator = None
    if config.seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(config.seed))

    loader_kwargs = {
        "dataset": dataset,
        "batch_size": int(config.batch_size),
        "shuffle": shuffle,
        "num_workers": int(config.num_workers),
        "pin_memory": config.pin_memory,
        "drop_last": config.drop_last,
        "timeout": float(config.timeout),
        "collate_fn": collate_fn,
        "generator": generator,
    }

    if config.num_workers > 0:
        if config.prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(config.prefetch_factor)
        loader_kwargs["persistent_workers"] = config.persistent_workers

    return DataLoader(**loader_kwargs)


__all__ = [
    "DataLoaderConfig",
    "create_data_loader",
]

