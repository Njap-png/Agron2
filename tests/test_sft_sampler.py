import pytest

from training.sampler import StatefulRandomBatchSampler


def test_same_seed_produces_same_initial_order():
    first = StatefulRandomBatchSampler(20, 4, seed=123)
    second = StatefulRandomBatchSampler(20, 4, seed=123)

    assert first.permutation == second.permutation


def test_different_seeds_produce_different_initial_orders():
    first = StatefulRandomBatchSampler(100, 10, seed=123)
    second = StatefulRandomBatchSampler(100, 10, seed=456)

    assert first.permutation != second.permutation


def test_batches_cover_dataset_and_keep_final_partial_batch():
    sampler = StatefulRandomBatchSampler(10, 4, seed=42)

    batches = list(sampler)

    assert len(batches) == 3
    assert [len(batch) for batch in batches] == [4, 4, 2]

    flattened = [index for batch in batches for index in batch]

    assert sorted(flattened) == list(range(10))
    assert sampler.cursor == 10


def test_each_epoch_reshuffles_deterministically():
    first = StatefulRandomBatchSampler(100, 10, seed=42)
    second = StatefulRandomBatchSampler(100, 10, seed=42)

    first_epoch_one = first.permutation.copy()
    second_epoch_one = second.permutation.copy()

    assert first_epoch_one == second_epoch_one

    list(first)
    list(second)

    first.start_next_epoch()
    second.start_next_epoch()

    assert first.permutation == second.permutation
    assert first.permutation != first_epoch_one
    assert first.epoch == 1
    assert second.epoch == 1


def test_cannot_start_next_epoch_before_current_epoch_finishes():
    sampler = StatefulRandomBatchSampler(10, 4, seed=42)

    with pytest.raises(RuntimeError):
        sampler.start_next_epoch()


def test_state_restoration_reproduces_exact_remaining_batches():
    original = StatefulRandomBatchSampler(23, 5, seed=42)

    iterator = iter(original)
    first_batch = next(iterator)

    saved_state = original.state_dict()

    expected_remaining = list(original)

    restored = StatefulRandomBatchSampler(23, 5, seed=42)
    restored.load_state_dict(saved_state)

    actual_remaining = list(restored)

    assert first_batch
    assert actual_remaining == expected_remaining
    assert restored.cursor == original.cursor == 23


def test_restoration_preserves_future_epoch_shuffle():
    original = StatefulRandomBatchSampler(30, 6, seed=42)

    list(original)
    saved_state = original.state_dict()

    restored = StatefulRandomBatchSampler(30, 6, seed=42)
    restored.load_state_dict(saved_state)

    original.start_next_epoch()
    restored.start_next_epoch()

    assert restored.permutation == original.permutation


def test_state_rejects_different_dataset_size():
    original = StatefulRandomBatchSampler(20, 4, seed=42)
    restored = StatefulRandomBatchSampler(21, 4, seed=42)

    with pytest.raises(ValueError, match="dataset_size"):
        restored.load_state_dict(original.state_dict())


def test_state_rejects_different_batch_size():
    original = StatefulRandomBatchSampler(20, 4, seed=42)
    restored = StatefulRandomBatchSampler(20, 5, seed=42)

    with pytest.raises(ValueError, match="batch_size"):
        restored.load_state_dict(original.state_dict())


def test_state_rejects_invalid_permutation():
    sampler = StatefulRandomBatchSampler(10, 2, seed=42)
    state = sampler.state_dict()
    state["permutation"][0] = state["permutation"][1]

    with pytest.raises(ValueError, match="permutation"):
        sampler.load_state_dict(state)


def test_state_rejects_cursor_beyond_dataset():
    sampler = StatefulRandomBatchSampler(10, 2, seed=42)
    state = sampler.state_dict()
    state["cursor"] = 11

    with pytest.raises(ValueError, match="cursor"):
        sampler.load_state_dict(state)


def test_state_rejects_missing_fields():
    sampler = StatefulRandomBatchSampler(10, 2, seed=42)
    state = sampler.state_dict()
    del state["generator_state"]

    with pytest.raises(ValueError, match="fields"):
        sampler.load_state_dict(state)


@pytest.mark.parametrize(
    "dataset_size,batch_size,seed",
    [
        (0, 2, 42),
        (10, 0, 42),
        (10, 2, -1),
        (True, 2, 42),
        (10, False, 42),
    ],
)
def test_constructor_rejects_invalid_arguments(
    dataset_size,
    batch_size,
    seed,
):
    with pytest.raises((TypeError, ValueError)):
        StatefulRandomBatchSampler(dataset_size, batch_size, seed)
