import pytest
import torch

from core.learning.reinforcement.a2c_buffer import A2CRolloutBuffer


@pytest.fixture
def buffer():
    return A2CRolloutBuffer()


def test_empty_buffer_length(buffer):
    assert len(buffer) == 0


def test_add_transition(buffer):
    buffer.add([1.0, 2.0], 1, 1.5, 0.5, 0.8)

    assert len(buffer) == 1
    assert buffer.actions == [1]
    assert buffer.rewards == [1.5]


def test_observation_is_copied(buffer):
    observation = torch.tensor([1.0, 2.0])
    buffer.add(observation, 0, 1.0, 0.5, 0.5)

    observation[0] = 99.0

    assert buffer.observations[0][0].item() == 1.0


def test_rejects_invalid_actions(buffer):
    for action in [True, False, 1.5, "left", None]:
        with pytest.raises(TypeError):
            buffer.add([1.0], action, 1.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "reward,value,next_value",
    [
        (float("nan"), 0.0, 0.0),
        (1.0, float("inf"), 0.0),
        (1.0, 0.0, float("-inf")),
    ],
)
def test_rejects_nonfinite_scalars(
    buffer, reward, value, next_value
):
    with pytest.raises(ValueError):
        buffer.add([1.0], 0, reward, value, next_value)


@pytest.mark.parametrize(
    "terminated,truncated",
    [
        (1, False),
        (False, 0),
        (True, True),
    ],
)
def test_rejects_invalid_episode_flags(
    buffer, terminated, truncated
):
    with pytest.raises((TypeError, ValueError)):
        buffer.add(
            [1.0], 0, 1.0, 0.0, 0.0,
            terminated=terminated,
            truncated=truncated,
        )


@pytest.mark.parametrize(
    "observation",
    [
        [],
        [[1.0, 2.0]],
        [True, False],
        [1 + 2j, 2],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        ["invalid"],
    ],
)
def test_rejects_invalid_observations(buffer, observation):
    with pytest.raises((TypeError, ValueError)):
        buffer.add(observation, 0, 1.0, 0.0, 0.0)


def test_rejects_inconsistent_observation_shapes(buffer):
    buffer.add([1.0, 2.0], 0, 1.0, 0.0, 0.0)

    with pytest.raises(ValueError):
        buffer.add([1.0, 2.0, 3.0], 0, 1.0, 0.0, 0.0)


def test_terminal_return_does_not_bootstrap(buffer):
    buffer.add([1.0], 0, 5.0, 1.0, 100.0, terminated=True)

    returns = buffer.compute_returns(0.9)

    assert torch.allclose(returns, torch.tensor([5.0]))


def test_truncation_bootstraps(buffer):
    buffer.add([1.0], 0, 2.0, 0.5, 4.0, truncated=True)

    returns = buffer.compute_returns(0.9)

    assert torch.allclose(returns, torch.tensor([5.6]))


def test_unfinished_rollout_bootstraps(buffer):
    buffer.add([1.0], 0, 2.0, 0.5, 4.0)

    returns = buffer.compute_returns(0.9)

    assert torch.allclose(returns, torch.tensor([5.6]))


def test_multiple_episode_boundaries():
    buffer = A2CRolloutBuffer()

    buffer.add([1.0], 0, 1.0, 0.0, 2.0, truncated=True)
    buffer.add([2.0], 0, 10.0, 0.0, 3.0, terminated=True)
    buffer.add([3.0], 0, 4.0, 0.0, 5.0)

    returns = buffer.compute_returns(0.5)

    expected = torch.tensor([2.0, 10.0, 6.5])

    assert torch.allclose(returns, expected)


def test_discount_factor_zero(buffer):
    buffer.add([1.0], 0, 3.0, 0.0, 100.0)

    assert torch.allclose(
        buffer.compute_returns(0.0),
        torch.tensor([3.0]),
    )


def test_discount_factor_one(buffer):
    buffer.add([1.0], 0, 2.0, 0.0, 4.0)

    assert torch.allclose(
        buffer.compute_returns(1.0),
        torch.tensor([6.0]),
    )


@pytest.mark.parametrize("gamma", [-0.1, 1.1, float("nan"), float("inf")])
def test_rejects_invalid_gamma(buffer, gamma):
    buffer.add([1.0], 0, 1.0, 0.0, 0.0)

    with pytest.raises(ValueError):
        buffer.compute_returns(gamma)


def test_rejects_boolean_gamma(buffer):
    buffer.add([1.0], 0, 1.0, 0.0, 0.0)

    with pytest.raises(TypeError):
        buffer.compute_returns(True)


def test_rejects_empty_returns(buffer):
    with pytest.raises(ValueError):
        buffer.compute_returns()


def test_rejects_empty_batch(buffer):
    with pytest.raises(ValueError):
        buffer.get_batch()


def test_batch_shapes_and_types(buffer):
    buffer.add([1.0, 2.0], 0, 1.0, 0.2, 0.3)
    buffer.add([3.0, 4.0], 1, 2.0, 0.3, 0.4, terminated=True)

    batch = buffer.get_batch()

    assert batch["observations"].shape == (2, 2)
    assert batch["actions"].shape == (2,)
    assert batch["rewards"].shape == (2,)
    assert batch["values"].shape == (2,)
    assert batch["next_values"].shape == (2,)
    assert batch["terminated"].dtype == torch.bool
    assert batch["truncated"].dtype == torch.bool
    assert batch["actions"].dtype == torch.long


def test_reset_clears_buffer(buffer):
    buffer.add([1.0], 0, 1.0, 0.0, 0.0)
    buffer.reset()

    assert len(buffer) == 0
    assert buffer.observations == []
    assert buffer.actions == []
    assert buffer.rewards == []


def test_batch_does_not_change_stored_data(buffer):
    buffer.add([1.0], 0, 1.0, 0.0, 0.0)

    batch = buffer.get_batch()
    batch["observations"][0, 0] = 99.0

    assert buffer.observations[0][0].item() == 1.0


def test_returns_are_finite(buffer):
    buffer.add([1.0], 0, 1.0, 0.0, 0.5, terminated=True)

    returns = buffer.compute_returns()

    assert torch.isfinite(returns).all()


def test_longer_discounted_rollout():
    buffer = A2CRolloutBuffer()

    for index in range(10):
        buffer.add(
            [float(index)],
            0,
            1.0,
            0.0,
            0.0,
            terminated=index == 9,
        )

    returns = buffer.compute_returns(0.9)

    expected_first = sum(0.9 ** index for index in range(10))

    assert abs(returns[0].item() - expected_first) < 1e-5
    assert returns[-1].item() == 1.0
