import pytest
import torch
from torch.utils.data import Dataset, IterableDataset

from core.learning.data_loading import (
    DataLoaderConfig,
    create_data_loader,
)


class NumberDataset(Dataset):
    def __init__(self, size=12):
        self.values = list(range(size))

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


class NumberStream(IterableDataset):
    def __init__(self, size=12):
        self.size = size

    def __iter__(self):
        yield from range(self.size)


def test_map_dataset_loads_batches():
    loader = create_data_loader(
        NumberDataset(),
        DataLoaderConfig(batch_size=4, shuffle=False),
    )

    batches = list(loader)

    assert len(batches) == 3
    assert batches[0].tolist() == [0, 1, 2, 3]


def test_map_dataset_shuffles_by_default():
    loader = create_data_loader(NumberDataset())

    assert loader.sampler.__class__.__name__ == "RandomSampler"


def test_map_dataset_can_disable_shuffling():
    loader = create_data_loader(
        NumberDataset(),
        DataLoaderConfig(shuffle=False),
    )

    assert loader.sampler.__class__.__name__ == "SequentialSampler"


def test_seed_makes_shuffle_reproducible():
    config = DataLoaderConfig(batch_size=12, seed=123)

    first = torch.cat(list(create_data_loader(NumberDataset(), config))).tolist()
    second = torch.cat(list(create_data_loader(NumberDataset(), config))).tolist()

    assert first == second


def test_iterable_dataset_loads_without_shuffling():
    loader = create_data_loader(
        NumberStream(),
        DataLoaderConfig(batch_size=4),
    )

    batches = list(loader)

    assert len(batches) == 3
    assert batches[0].tolist() == [0, 1, 2, 3]


def test_iterable_dataset_rejects_shuffling():
    with pytest.raises(ValueError, match="IterableDataset"):
        create_data_loader(
            NumberStream(),
            DataLoaderConfig(shuffle=True),
        )


def test_zero_workers_is_safe_default():
    loader = create_data_loader(NumberDataset())

    assert loader.num_workers == 0
    assert loader.pin_memory is False


def test_prefetch_and_persistent_workers_with_workers():
    loader = create_data_loader(
        NumberDataset(),
        DataLoaderConfig(
            num_workers=1,
            prefetch_factor=3,
            persistent_workers=True,
        ),
    )

    assert loader.num_workers == 1
    assert loader.prefetch_factor == 3
    assert loader.persistent_workers is True


def test_collate_function_is_supported():
    loader = create_data_loader(
        NumberDataset(4),
        DataLoaderConfig(batch_size=4, shuffle=False),
        collate_fn=lambda batch: torch.tensor(batch).sum(),
    )

    assert next(iter(loader)).item() == 6


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"batch_size": 0}, ValueError),
        ({"batch_size": True}, TypeError),
        ({"num_workers": -1}, ValueError),
        ({"num_workers": 1.5}, TypeError),
        ({"prefetch_factor": 0}, ValueError),
        ({"persistent_workers": True}, ValueError),
        ({"seed": -1}, ValueError),
        ({"seed": True}, TypeError),
        ({"shuffle": "yes"}, TypeError),
        ({"pin_memory": 1}, TypeError),
        ({"timeout": -1}, ValueError),
        ({"timeout": 1}, ValueError),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, error):
    with pytest.raises(error):
        DataLoaderConfig(**kwargs)


def test_invalid_dataset_is_rejected():
    with pytest.raises(TypeError, match="dataset"):
        create_data_loader([1, 2, 3])


def test_invalid_config_type_is_rejected():
    with pytest.raises(TypeError, match="config"):
        create_data_loader(NumberDataset(), config={})


def test_prefetch_is_not_passed_when_workers_are_disabled():
    loader = create_data_loader(
        NumberDataset(),
        DataLoaderConfig(num_workers=0, prefetch_factor=2),
    )

    assert loader.num_workers == 0
    assert loader.prefetch_factor is None


