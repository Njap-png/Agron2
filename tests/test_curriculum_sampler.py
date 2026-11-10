import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from core.learning.curriculum.sampler import CurriculumSampler


@pytest.fixture
def scores():
    return [0.1, 0.8, 0.3, 0.9, 0.2, 0.7, 0.4, 0.6, 0.5, 1.0]


def test_sampler_starts_with_easiest_examples(scores):
    sampler = CurriculumSampler(scores, start_fraction=0.3)

    indices = list(sampler)

    assert len(indices) == 3
    assert set(indices) == {0, 2, 4}


def test_sampler_progressively_expands_eligible_examples(scores):
    sampler = CurriculumSampler(
        scores,
        start_fraction=0.25,
        warmup_epochs=4,
    )

    counts = []

    for epoch in range(4):
        sampler.set_epoch(epoch)
        counts.append(len(sampler))

    assert counts == [3, 6, 8, 10]


def test_sampler_uses_all_examples_after_warmup(scores):
    sampler = CurriculumSampler(scores, warmup_epochs=3)
    sampler.set_epoch(2)

    assert set(sampler) == set(range(len(scores)))


def test_sampler_returns_each_eligible_example_once(scores):
    sampler = CurriculumSampler(scores, warmup_epochs=3)

    for epoch in range(3):
        sampler.set_epoch(epoch)
        indices = list(sampler)

        assert len(indices) == len(set(indices))
        assert len(indices) == len(sampler)


def test_sampler_is_reproducible_for_same_epoch(scores):
    first = CurriculumSampler(scores, seed=42)
    second = CurriculumSampler(scores, seed=42)

    first.set_epoch(4)
    second.set_epoch(4)

    assert list(first) == list(second)


def test_sampler_order_changes_between_epochs(scores):
    sampler = CurriculumSampler(
        scores,
        start_fraction=1.0,
        seed=42,
    )

    sampler.set_epoch(0)
    first = list(sampler)

    sampler.set_epoch(1)
    second = list(sampler)

    assert first != second


def test_sampler_supports_tensor_scores():
    sampler = CurriculumSampler(torch.tensor([0.1, 0.2, 0.3]))

    assert len(sampler) == 1


def test_sampler_preserves_input_scores(scores):
    original = list(scores)

    CurriculumSampler(scores)

    assert scores == original


def test_sampler_handles_equal_difficulty_scores():
    sampler = CurriculumSampler(
        [0.5, 0.5, 0.5, 0.5],
        start_fraction=0.5,
    )

    assert len(sampler) == 2
    assert set(sampler) == {0, 1}


def test_sampler_supports_single_example():
    sampler = CurriculumSampler([0.5])

    assert len(sampler) == 1
    assert list(sampler) == [0]


def test_sampler_supports_one_epoch_warmup(scores):
    sampler = CurriculumSampler(scores, warmup_epochs=1)

    assert len(sampler) == len(scores)


def test_sampler_supports_dataloader(scores):
    dataset = TensorDataset(torch.arange(len(scores)))
    sampler = CurriculumSampler(scores, warmup_epochs=3)

    sampler.set_epoch(2)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler)

    loaded = [
        item.item()
        for batch in loader
        for item in batch[0]
    ]

    assert len(loaded) == len(scores)
    assert set(loaded) == set(range(len(scores)))


def test_sampler_state_restores_epoch_and_sampling(scores):
    original = CurriculumSampler(scores, seed=17, warmup_epochs=5)
    original.set_epoch(3)

    state = original.state_dict()

    restored = CurriculumSampler(scores, seed=17, warmup_epochs=5)
    restored.load_state_dict(state)

    assert restored.epoch == original.epoch
    assert list(restored) == list(original)


def test_sampler_state_contains_required_fields(scores):
    sampler = CurriculumSampler(scores)

    assert set(sampler.state_dict()) == {
        "difficulty_scores",
        "start_fraction",
        "warmup_epochs",
        "seed",
        "epoch",
    }


@pytest.mark.parametrize("value", [True, "0.5", None])
def test_sampler_rejects_invalid_start_fraction_type(scores, value):
    with pytest.raises(TypeError):
        CurriculumSampler(scores, start_fraction=value)


@pytest.mark.parametrize("value", [0, -0.1, 1.1, float("nan"), float("inf")])
def test_sampler_rejects_invalid_start_fraction(scores, value):
    with pytest.raises(ValueError):
        CurriculumSampler(scores, start_fraction=value)


@pytest.mark.parametrize("value", [True, 1.5, "10"])
def test_sampler_rejects_invalid_warmup_type(scores, value):
    with pytest.raises(TypeError):
        CurriculumSampler(scores, warmup_epochs=value)


def test_sampler_rejects_non_positive_warmup(scores):
    with pytest.raises(ValueError):
        CurriculumSampler(scores, warmup_epochs=0)


@pytest.mark.parametrize("value", [True, 1.5, "42"])
def test_sampler_rejects_invalid_seed_type(scores, value):
    with pytest.raises(TypeError):
        CurriculumSampler(scores, seed=value)


def test_sampler_rejects_negative_seed(scores):
    with pytest.raises(ValueError):
        CurriculumSampler(scores, seed=-1)


def test_sampler_rejects_non_numeric_scores():
    with pytest.raises(TypeError):
        CurriculumSampler(["easy", "hard"])


def test_sampler_rejects_boolean_scores():
    with pytest.raises(TypeError):
        CurriculumSampler([True, False])


def test_sampler_rejects_complex_scores():
    with pytest.raises(TypeError):
        CurriculumSampler([1 + 2j, 3 + 4j])


def test_sampler_rejects_empty_scores():
    with pytest.raises(ValueError):
        CurriculumSampler([])


def test_sampler_rejects_multidimensional_scores():
    with pytest.raises(ValueError):
        CurriculumSampler([[0.1, 0.2], [0.3, 0.4]])


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_sampler_rejects_non_finite_scores(value):
    with pytest.raises(ValueError):
        CurriculumSampler([0.1, value])


@pytest.mark.parametrize("value", [True, 1.5, "2"])
def test_sampler_rejects_invalid_epoch_type(scores, value):
    sampler = CurriculumSampler(scores)

    with pytest.raises(TypeError):
        sampler.set_epoch(value)


def test_sampler_rejects_negative_epoch(scores):
    sampler = CurriculumSampler(scores)

    with pytest.raises(ValueError):
        sampler.set_epoch(-1)


def test_sampler_rejects_non_mapping_state(scores):
    sampler = CurriculumSampler(scores)

    with pytest.raises(TypeError):
        sampler.load_state_dict([])


def test_sampler_rejects_incomplete_state(scores):
    sampler = CurriculumSampler(scores)

    with pytest.raises(ValueError):
        sampler.load_state_dict({"epoch": 2})


def test_sampler_rejects_different_difficulty_scores(scores):
    sampler = CurriculumSampler(scores)
    state = sampler.state_dict()
    state["difficulty_scores"][0] = 99.0

    with pytest.raises(ValueError):
        sampler.load_state_dict(state)


def test_sampler_rejects_different_start_fraction(scores):
    sampler = CurriculumSampler(scores, start_fraction=0.25)
    state = sampler.state_dict()
    state["start_fraction"] = 0.5

    with pytest.raises(ValueError):
        sampler.load_state_dict(state)


def test_sampler_rejects_different_warmup(scores):
    sampler = CurriculumSampler(scores, warmup_epochs=10)
    state = sampler.state_dict()
    state["warmup_epochs"] = 5

    with pytest.raises(ValueError):
        sampler.load_state_dict(state)


def test_sampler_rejects_different_seed(scores):
    sampler = CurriculumSampler(scores, seed=42)
    state = sampler.state_dict()
    state["seed"] = 99

    with pytest.raises(ValueError):
        sampler.load_state_dict(state)


def test_sampler_rejects_invalid_epoch_in_state(scores):
    sampler = CurriculumSampler(scores)
    state = sampler.state_dict()
    state["epoch"] = -1

    with pytest.raises(ValueError):
        sampler.load_state_dict(state)
