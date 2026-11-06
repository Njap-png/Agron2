import pytest

from core.learning.reinforcement.transitions import Transition
from core.learning.reinforcement.replay_buffer import ExperienceReplayBuffer


def make_transition(index):
    return Transition(
        state=index,
        action=index % 2,
        reward=float(index),
        next_state=index + 1,
        terminated=False,
        truncated=False,
    )


def test_buffer_starts_empty():
    buffer = ExperienceReplayBuffer(capacity=5)

    assert len(buffer) == 0
    assert buffer.is_empty


def test_buffer_stores_transitions():
    buffer = ExperienceReplayBuffer(capacity=5)

    buffer.add(make_transition(1))
    buffer.add(make_transition(2))

    assert len(buffer) == 2


def test_buffer_respects_capacity():
    buffer = ExperienceReplayBuffer(capacity=3)

    for index in range(5):
        buffer.add(make_transition(index))

    assert len(buffer) == 3


def test_buffer_discards_oldest_transition_when_full():
    buffer = ExperienceReplayBuffer(capacity=2)

    buffer.add(make_transition(1))
    buffer.add(make_transition(2))
    buffer.add(make_transition(3))

    sampled = buffer.sample(2)
    stored_states = {item.state for item in sampled}

    assert stored_states == {2, 3}


def test_sampling_returns_requested_batch_size():
    buffer = ExperienceReplayBuffer(capacity=10)

    for index in range(8):
        buffer.add(make_transition(index))

    assert len(buffer.sample(4)) == 4


def test_sampling_does_not_repeat_transitions():
    buffer = ExperienceReplayBuffer(capacity=10)

    for index in range(10):
        buffer.add(make_transition(index))

    sampled = buffer.sample(10)

    assert len({item.state for item in sampled}) == 10


def test_sampling_is_reproducible_with_same_seed():
    first = ExperienceReplayBuffer(capacity=10, seed=42)
    second = ExperienceReplayBuffer(capacity=10, seed=42)

    for index in range(10):
        first.add(make_transition(index))
        second.add(make_transition(index))

    first_sample = [item.state for item in first.sample(5)]
    second_sample = [item.state for item in second.sample(5)]

    assert first_sample == second_sample


def test_sampling_rejects_empty_buffer():
    buffer = ExperienceReplayBuffer(capacity=5)

    with pytest.raises(ValueError):
        buffer.sample(1)


def test_sampling_rejects_oversized_batch():
    buffer = ExperienceReplayBuffer(capacity=5)
    buffer.add(make_transition(1))

    with pytest.raises(ValueError):
        buffer.sample(2)


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True, "5", None])
def test_invalid_capacity_is_rejected(capacity):
    with pytest.raises((TypeError, ValueError)):
        ExperienceReplayBuffer(capacity=capacity)


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True, "2", None])
def test_invalid_batch_size_is_rejected(batch_size):
    buffer = ExperienceReplayBuffer(capacity=5)
    buffer.add(make_transition(1))

    with pytest.raises((TypeError, ValueError)):
        buffer.sample(batch_size)


def test_buffer_rejects_non_transition():
    buffer = ExperienceReplayBuffer(capacity=5)

    with pytest.raises(TypeError):
        buffer.add({"state": 1})


def test_clear_removes_all_transitions():
    buffer = ExperienceReplayBuffer(capacity=5)

    buffer.add(make_transition(1))
    buffer.add(make_transition(2))
    buffer.clear()

    assert len(buffer) == 0
    assert buffer.is_empty
