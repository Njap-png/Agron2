import numpy as np
import pytest

from core.learning.reinforcement.transitions import Transition
from core.learning.reinforcement.prioritized_replay_buffer import (
    PrioritizedExperienceReplayBuffer,
)


def make_transition(index):
    return Transition(
        state=index,
        action=index % 2,
        reward=float(index),
        next_state=index + 1,
        terminated=False,
        truncated=False,
    )


def make_buffer(capacity=10, **kwargs):
    return PrioritizedExperienceReplayBuffer(
        capacity=capacity,
        seed=42,
        **kwargs,
    )


def test_buffer_starts_empty():
    buffer = make_buffer()

    assert len(buffer) == 0
    assert buffer.is_empty
    assert buffer.total_priority == 0.0


def test_buffer_adds_transition():
    buffer = make_buffer()
    index = buffer.add(make_transition(1))

    assert index == 0
    assert len(buffer) == 1
    assert not buffer.is_empty


def test_buffer_respects_capacity():
    buffer = make_buffer(capacity=3)

    for index in range(5):
        buffer.add(make_transition(index))

    assert len(buffer) == 3


def test_buffer_overwrites_oldest_transition():
    buffer = make_buffer(capacity=2)

    buffer.add(make_transition(1))
    buffer.add(make_transition(2))
    buffer.add(make_transition(3))

    transitions, _, _ = buffer.sample(2)

    assert {item.state for item in transitions} == {2, 3}


def test_sampling_returns_requested_batch():
    buffer = make_buffer()

    for index in range(8):
        buffer.add(make_transition(index))

    transitions, indices, weights = buffer.sample(4)

    assert len(transitions) == 4
    assert len(indices) == 4
    assert weights.shape == (4,)


def test_sampling_returns_valid_indices():
    buffer = make_buffer()

    for index in range(5):
        buffer.add(make_transition(index))

    _, indices, _ = buffer.sample(3)

    assert all(0 <= index < 5 for index in indices)


def test_sampling_returns_finite_positive_weights():
    buffer = make_buffer()

    for index in range(5):
        buffer.add(make_transition(index))

    _, _, weights = buffer.sample(5)

    assert np.isfinite(weights).all()
    assert (weights > 0).all()


def test_importance_weights_are_normalized():
    buffer = make_buffer()

    for index in range(5):
        buffer.add(make_transition(index))

    _, _, weights = buffer.sample(5)

    assert np.isclose(weights.max(), 1.0)


def test_sampling_is_reproducible_with_same_seed():
    first = make_buffer()
    second = make_buffer()

    for index in range(10):
        first.add(make_transition(index))
        second.add(make_transition(index))

    first_sample = first.sample(5)
    second_sample = second.sample(5)

    assert first_sample[1] == second_sample[1]
    np.testing.assert_array_equal(first_sample[2], second_sample[2])


def test_higher_priority_receives_more_sampling_mass():
    buffer = make_buffer(capacity=2, alpha=1.0)

    buffer.add(make_transition(0), priority=1.0)
    buffer.add(make_transition(1), priority=9.0)

    assert np.isclose(
        buffer.total_priority,
        (1.0 + buffer.priority_epsilon)
        + (9.0 + buffer.priority_epsilon),
    )


def test_priority_update_changes_tree_total():
    buffer = make_buffer(capacity=3)

    for index in range(3):
        buffer.add(make_transition(index), priority=1.0)

    previous_total = buffer.total_priority

    buffer.update_priorities([0], [10.0])

    assert buffer.total_priority > previous_total


def test_priority_update_accepts_index_zero():
    buffer = make_buffer()
    buffer.add(make_transition(0))

    buffer.update_priorities([0], [2.0])

    assert buffer.total_priority > 0.0


def test_priority_update_accepts_zero_td_error():
    buffer = make_buffer()
    buffer.add(make_transition(0))

    buffer.update_priorities([0], [0.0])

    assert buffer.total_priority > 0.0


def test_new_transitions_receive_maximum_priority():
    buffer = make_buffer(capacity=3)

    buffer.add(make_transition(0), priority=5.0)
    buffer.add(make_transition(1))

    assert buffer.total_priority == pytest.approx(
        (5.0 + buffer.priority_epsilon) ** buffer.alpha
        + (5.0 + buffer.priority_epsilon) ** buffer.alpha
    )


def test_clear_removes_all_transitions_and_priorities():
    buffer = make_buffer()

    for index in range(3):
        buffer.add(make_transition(index))

    buffer.clear()

    assert buffer.is_empty
    assert len(buffer) == 0
    assert buffer.total_priority == 0.0


def test_sampling_rejects_empty_buffer():
    buffer = make_buffer()

    with pytest.raises(ValueError):
        buffer.sample(1)


def test_sampling_rejects_oversized_batch():
    buffer = make_buffer()
    buffer.add(make_transition(0))

    with pytest.raises(ValueError):
        buffer.sample(2)


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True, "5", None])
def test_invalid_capacity_is_rejected(capacity):
    with pytest.raises((TypeError, ValueError)):
        make_buffer(capacity=capacity)


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_alpha_is_rejected(alpha):
    with pytest.raises((TypeError, ValueError)):
        make_buffer(alpha=alpha)


@pytest.mark.parametrize("beta", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_beta_is_rejected(beta):
    with pytest.raises((TypeError, ValueError)):
        make_buffer(beta=beta)


@pytest.mark.parametrize(
    "priority_epsilon",
    [0, -1, float("nan"), float("inf"), True, "0.1"],
)
def test_invalid_priority_epsilon_is_rejected(priority_epsilon):
    with pytest.raises((TypeError, ValueError)):
        make_buffer(priority_epsilon=priority_epsilon)


@pytest.mark.parametrize("priority", [-1, float("nan"), float("inf"), True])
def test_invalid_priority_is_rejected(priority):
    buffer = make_buffer()

    with pytest.raises((TypeError, ValueError)):
        buffer.add(make_transition(0), priority=priority)


def test_priority_update_rejects_mismatched_lengths():
    buffer = make_buffer()
    buffer.add(make_transition(0))

    with pytest.raises(ValueError):
        buffer.update_priorities([0], [1.0, 2.0])


@pytest.mark.parametrize("index", [-1, 1, 1.5, True, "0"])
def test_priority_update_rejects_invalid_indices(index):
    buffer = make_buffer()
    buffer.add(make_transition(0))

    with pytest.raises((TypeError, ValueError)):
        buffer.update_priorities([index], [1.0])


def test_priority_update_rejects_invalid_priorities():
    buffer = make_buffer()
    buffer.add(make_transition(0))

    with pytest.raises((TypeError, ValueError)):
        buffer.update_priorities([0], [-1.0])


def test_sampling_rejects_invalid_batch_size():
    buffer = make_buffer()
    buffer.add(make_transition(0))

    with pytest.raises((TypeError, ValueError)):
        buffer.sample(True)
