import pytest
import torch

from core.learning.reinforcement.ppo_buffer import PPORolloutBuffer


def test_buffer_starts_empty():
    buffer = PPORolloutBuffer()

    assert len(buffer) == 0
    assert not buffer


def test_buffer_stores_discrete_transition():
    buffer = PPORolloutBuffer()

    buffer.add(
        [0.1, 0.2],
        1,
        1.0,
        0.5,
        -0.7,
        0.6,
    )

    assert len(buffer) == 1
    assert buffer.actions[0].item() == 1
    assert buffer.rewards == [1.0]


def test_buffer_stores_continuous_transition():
    buffer = PPORolloutBuffer()

    buffer.add(
        [0.1, 0.2],
        [0.5, -0.5],
        1.0,
        0.5,
        -1.2,
        0.6,
    )

    assert torch.equal(
        buffer.actions[0],
        torch.tensor([0.5, -0.5]),
    )


def test_buffer_rejects_invalid_gamma():
    with pytest.raises(ValueError):
        PPORolloutBuffer(gamma=1.1)


def test_buffer_rejects_invalid_gae_lambda():
    with pytest.raises(ValueError):
        PPORolloutBuffer(gae_lambda=-0.1)


def test_buffer_rejects_boolean_gamma():
    with pytest.raises(TypeError):
        PPORolloutBuffer(gamma=True)


def test_buffer_rejects_non_finite_observation():
    buffer = PPORolloutBuffer()

    with pytest.raises(ValueError):
        buffer.add(
            [float("nan"), 0.0],
            0,
            1.0,
            0.5,
            -0.5,
            0.6,
        )


def test_buffer_rejects_non_finite_reward():
    buffer = PPORolloutBuffer()

    with pytest.raises(ValueError):
        buffer.add(
            [0.0, 0.0],
            0,
            float("inf"),
            0.5,
            -0.5,
            0.6,
        )


def test_buffer_rejects_boolean_action():
    buffer = PPORolloutBuffer()

    with pytest.raises(TypeError):
        buffer.add([0.0], True, 1.0, 0.5, -0.5, 0.6)


def test_buffer_rejects_invalid_termination_flags():
    buffer = PPORolloutBuffer()

    with pytest.raises(TypeError):
        buffer.add(
            [0.0],
            0,
            1.0,
            0.5,
            -0.5,
            0.6,
            terminated=1,
        )


def test_buffer_rejects_inconsistent_observation_shapes():
    buffer = PPORolloutBuffer()

    buffer.add([0.0, 0.0], 0, 1.0, 0.5, -0.5, 0.6)

    with pytest.raises(ValueError):
        buffer.add([0.0], 0, 1.0, 0.5, -0.5, 0.6)


def test_buffer_rejects_inconsistent_action_shapes():
    buffer = PPORolloutBuffer()

    buffer.add([0.0], [0.1, 0.2], 1.0, 0.5, -0.5, 0.6)

    with pytest.raises(ValueError):
        buffer.add([0.0], [0.1], 1.0, 0.5, -0.5, 0.6)


def test_empty_buffer_rejects_advantage_calculation():
    buffer = PPORolloutBuffer()

    with pytest.raises(RuntimeError):
        buffer.compute_returns_and_advantages()


def test_empty_buffer_rejects_batch_creation():
    buffer = PPORolloutBuffer()

    with pytest.raises(RuntimeError):
        buffer.get_batch()


def test_terminated_transition_does_not_bootstrap():
    buffer = PPORolloutBuffer(gamma=0.9)

    buffer.add(
        [0.0],
        0,
        1.0,
        0.5,
        -0.5,
        10.0,
        terminated=True,
    )

    advantages, returns = buffer.compute_returns_and_advantages()

    assert advantages.item() == pytest.approx(0.5)
    assert returns.item() == pytest.approx(1.0)


def test_truncated_transition_bootstraps_without_continuing_gae():
    buffer = PPORolloutBuffer(gamma=0.9)

    buffer.add(
        [0.0],
        0,
        1.0,
        0.5,
        -0.5,
        2.0,
        truncated=True,
    )

    advantages, returns = buffer.compute_returns_and_advantages()

    assert advantages.item() == pytest.approx(2.3)
    assert returns.item() == pytest.approx(2.8)


def test_non_terminal_transition_uses_next_value():
    buffer = PPORolloutBuffer(gamma=0.9, gae_lambda=0.95)

    buffer.add(
        [0.0],
        0,
        1.0,
        0.5,
        -0.5,
        2.0,
    )

    advantages, returns = buffer.compute_returns_and_advantages()

    assert advantages.item() == pytest.approx(2.3)
    assert returns.item() == pytest.approx(2.8)


def test_gae_stops_at_termination_boundary():
    buffer = PPORolloutBuffer(gamma=0.9, gae_lambda=1.0)

    buffer.add(
        [0.0],
        0,
        1.0,
        0.5,
        -0.5,
        0.0,
        terminated=True,
    )

    buffer.add(
        [1.0],
        1,
        2.0,
        1.0,
        -0.5,
        0.0,
        terminated=True,
    )

    advantages, _ = buffer.compute_returns_and_advantages()

    assert advantages[0].item() == pytest.approx(0.5)
    assert advantages[1].item() == pytest.approx(1.0)


def test_gae_stops_at_truncation_boundary():
    buffer = PPORolloutBuffer(gamma=0.9, gae_lambda=1.0)

    buffer.add(
        [0.0],
        0,
        1.0,
        0.5,
        -0.5,
        2.0,
        truncated=True,
    )

    buffer.add(
        [1.0],
        1,
        2.0,
        1.0,
        -0.5,
        0.0,
        terminated=True,
    )

    advantages, _ = buffer.compute_returns_and_advantages()

    assert advantages[0].item() == pytest.approx(2.3)
    assert advantages[1].item() == pytest.approx(1.0)


def test_batch_contains_all_required_fields():
    buffer = PPORolloutBuffer()

    for index in range(3):
        buffer.add(
            [float(index), 0.0],
            index % 2,
            1.0,
            0.5,
            -0.5,
            0.6,
            terminated=index == 2,
        )

    batch = buffer.get_batch()

    assert set(batch) == {
        "observations",
        "actions",
        "old_log_probabilities",
        "values",
        "advantages",
        "returns",
    }

    assert batch["observations"].shape == (3, 2)
    assert batch["actions"].shape == (3,)
    assert batch["advantages"].shape == (3,)
    assert batch["returns"].shape == (3,)


def test_buffer_clear_removes_all_transitions():
    buffer = PPORolloutBuffer()

    buffer.add([0.0], 0, 1.0, 0.5, -0.5, 0.6)
    buffer.clear()

    assert len(buffer) == 0
    assert not buffer


def test_buffer_preserves_stored_observation_from_mutation():
    buffer = PPORolloutBuffer()

    observation = torch.tensor([1.0, 2.0])
    buffer.add(observation, 0, 1.0, 0.5, -0.5, 0.6)

    observation.zero_()

    assert torch.equal(
        buffer.observations[0],
        torch.tensor([1.0, 2.0]),
    )

@pytest.mark.parametrize("invalid_action", [float("nan"), float("inf"), float("-inf")])
def test_buffer_rejects_non_finite_scalar_action(invalid_action):
    buffer = PPORolloutBuffer()

    with pytest.raises(ValueError):
        buffer.add(
            [0.0],
            invalid_action,
            1.0,
            0.5,
            -0.5,
            0.6,
        )

    assert len(buffer) == 0


def test_buffer_preserves_numpy_integer_action_dtype():
    import numpy as np

    buffer = PPORolloutBuffer()

    buffer.add(
        [0.0],
        np.int64(2),
        1.0,
        0.5,
        -0.5,
        0.6,
    )

    assert buffer.actions[0].dtype == torch.long
    assert buffer.actions[0].item() == 2


def test_buffer_rejects_non_finite_tensor_scalar_action():
    buffer = PPORolloutBuffer()

    with pytest.raises(ValueError):
        buffer.add(
            [0.0],
            torch.tensor(float("nan")),
            1.0,
            0.5,
            -0.5,
            0.6,
        )

    assert len(buffer) == 0



def test_buffer_rejects_non_finite_gae_advantages():
    buffer = PPORolloutBuffer(gamma=1.0, gae_lambda=1.0)

    buffer.add(
        [0.0], 0, 3.0e38, 0.0, -0.5, 0.0,
        terminated=False,
    )
    buffer.add(
        [0.0], 0, 3.0e38, 0.0, -0.5, 0.0,
        terminated=True,
    )

    with pytest.raises(ValueError, match="non-finite advantages"):
        buffer.compute_returns_and_advantages()


def test_buffer_rejects_non_finite_returns():
    buffer = PPORolloutBuffer(gamma=1.0, gae_lambda=0.0)

    buffer.add(
        [0.0],
        0,
        2.0e38,
        2.0e38,
        -0.5,
        2.0e38,
        terminated=False,
    )

    with pytest.raises(ValueError, match="non-finite returns"):
        buffer.compute_returns_and_advantages()
