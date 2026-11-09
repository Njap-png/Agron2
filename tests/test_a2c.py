import copy

import pytest
import torch

from core.learning.reinforcement.a2c import A2C


@pytest.fixture
def agent():
    return A2C(
        observation_dim=4,
        action_dim=3,
        hidden_dims=(32, 32),
        seed=42,
    )


def collect_rollout(agent, count=4):
    for index in range(count):
        observation = [
            float(index),
            0.1,
            0.2,
            0.3,
        ]
        next_observation = [
            float(index + 1),
            0.2,
            0.3,
            0.4,
        ]

        action, log_probability, value = agent.select_action(observation)

        agent.remember(
            observation=observation,
            action=action,
            reward=1.0,
            value=value,
            log_probability=log_probability,
            next_observation=next_observation,
            terminated=index == count - 1,
        )


def test_algorithm_name():
    assert A2C.learning_algorithm_name == "a2c"


def test_zero_argument_construction():
    model = A2C()
    assert not model.is_configured


def test_default_configuration_values():
    model = A2C()

    assert model.learning_rate == 3e-4
    assert model.gamma == 0.99
    assert model.value_coef == 0.5
    assert model.entropy_coef == 0.01
    assert model.gradient_clip == 0.5
    assert model.hidden_dims == (128, 128)


def test_constructor_configuration():
    model = A2C(4, 3, seed=42)

    assert model.is_configured
    assert model.observation_dim == 4
    assert model.action_dim == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0},
        {"learning_rate": -0.1},
        {"learning_rate": float("nan")},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"value_coef": -0.1},
        {"entropy_coef": -0.1},
        {"gradient_clip": 0},
        {"gradient_clip": -1},
        {"hidden_dims": ()},
        {"hidden_dims": (32, 0)},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        A2C(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": True},
        {"gamma": True},
        {"value_coef": True},
        {"entropy_coef": True},
        {"gradient_clip": True},
        {"hidden_dims": (True, 32)},
    ],
)
def test_rejects_boolean_configuration_values(kwargs):
    with pytest.raises(TypeError):
        A2C(**kwargs)


def test_requires_dimensions_together():
    with pytest.raises(ValueError):
        A2C(observation_dim=4)


def test_configure_after_construction():
    model = A2C(seed=42)

    model.configure(4, 3)

    assert model.is_configured
    assert model.network is not None
    assert model.optimizer is not None


def test_prevents_reconfiguration(agent):
    with pytest.raises(RuntimeError):
        agent.configure(4, 3)


def test_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        A2C(observation_dim=0, action_dim=3)

    with pytest.raises(TypeError):
        A2C(observation_dim=True, action_dim=3)


def test_rejects_unavailable_cuda():
    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            A2C(device="cuda")


def test_requires_configuration():
    model = A2C()

    with pytest.raises(RuntimeError):
        model.select_action([1.0, 2.0, 3.0, 4.0])


def test_select_action(agent):
    action, log_probability, value = agent.select_action(
        [1.0, 2.0, 3.0, 4.0]
    )

    assert action in range(3)
    assert isinstance(log_probability, float)
    assert isinstance(value, float)


def test_deterministic_action_selection(agent):
    observation = [1.0, 2.0, 3.0, 4.0]

    first = agent.select_action(observation, deterministic=True)
    second = agent.select_action(observation, deterministic=True)

    assert first[0] == second[0]


def test_predict_returns_valid_action(agent):
    action = agent.predict([1.0, 2.0, 3.0, 4.0])

    assert isinstance(action, int)
    assert 0 <= action < 3


def test_rejects_invalid_deterministic_flag(agent):
    with pytest.raises(TypeError):
        agent.select_action([1.0, 2.0, 3.0, 4.0], deterministic=1)


@pytest.mark.parametrize(
    "observation",
    [
        [1.0, 2.0],
        [[1.0, 2.0, 3.0, 4.0]],
        [True, False, True, False],
        [float("nan"), 0.0, 0.0, 0.0],
        [float("inf"), 0.0, 0.0, 0.0],
        [1 + 2j, 0, 0, 0],
    ],
)
def test_rejects_invalid_observations(agent, observation):
    with pytest.raises((TypeError, ValueError)):
        agent.select_action(observation)


def test_remember_adds_transition(agent):
    action, log_probability, value = agent.select_action(
        [1.0, 2.0, 3.0, 4.0]
    )

    agent.remember(
        [1.0, 2.0, 3.0, 4.0],
        action,
        1.0,
        value,
        log_probability,
        [2.0, 3.0, 4.0, 5.0],
    )

    assert len(agent.rollout_buffer) == 1


@pytest.mark.parametrize(
    "action",
    [True, False, 1.5, "one"],
)
def test_remember_rejects_invalid_action(agent, action):
    with pytest.raises(TypeError):
        agent.remember(
            [1.0, 2.0, 3.0, 4.0],
            action,
            1.0,
            0.0,
            0.0,
            [2.0, 3.0, 4.0, 5.0],
        )


def test_remember_rejects_out_of_range_action(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [1.0, 2.0, 3.0, 4.0],
            3,
            1.0,
            0.0,
            0.0,
            [2.0, 3.0, 4.0, 5.0],
        )


@pytest.mark.parametrize(
    "reward,value,log_probability",
    [
        (float("nan"), 0.0, 0.0),
        (1.0, float("inf"), 0.0),
        (1.0, 0.0, float("-inf")),
        (True, 0.0, 0.0),
    ],
)
def test_remember_rejects_invalid_scalars(
    agent, reward, value, log_probability
):
    with pytest.raises((TypeError, ValueError)):
        agent.remember(
            [1.0, 2.0, 3.0, 4.0],
            0,
            reward,
            value,
            log_probability,
            [2.0, 3.0, 4.0, 5.0],
        )


def test_remember_rejects_both_episode_flags(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [1.0, 2.0, 3.0, 4.0],
            0,
            1.0,
            0.0,
            0.0,
            [2.0, 3.0, 4.0, 5.0],
            terminated=True,
            truncated=True,
        )


def test_remember_rejects_invalid_episode_flags(agent):
    with pytest.raises(TypeError):
        agent.remember(
            [1.0, 2.0, 3.0, 4.0],
            0,
            1.0,
            0.0,
            0.0,
            [2.0, 3.0, 4.0, 5.0],
            terminated=1,
        )


def test_remember_rejects_mismatched_observation_dimensions(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [1.0, 2.0, 3.0, 4.0],
            0,
            1.0,
            0.0,
            0.0,
            [2.0, 3.0],
        )


def test_update_returns_none_for_empty_rollout(agent):
    assert agent.update() is None


def test_train_step_returns_none_for_empty_rollout(agent):
    assert agent.train_step() is None


def test_update_performs_one_optimization(agent):
    collect_rollout(agent)

    previous_parameters = [
        parameter.detach().clone()
        for parameter in agent.network.parameters()
    ]

    metrics = agent.update()

    assert metrics is not None
    assert agent.update_count == 1
    assert len(agent.rollout_buffer) == 0

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(
            previous_parameters,
            agent.network.parameters(),
        )
    )


def test_update_metrics_are_complete_and_finite(agent):
    collect_rollout(agent)

    metrics = agent.update()

    expected_keys = {
        "loss",
        "policy_loss",
        "value_loss",
        "entropy",
        "mean_advantage",
        "mean_return",
        "gradient_norm",
        "transitions",
        "updates",
    }

    assert set(metrics) == expected_keys
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_update_reports_transition_count(agent):
    collect_rollout(agent, count=5)

    metrics = agent.update()

    assert metrics["transitions"] == 5.0


def test_update_count_increments_once(agent):
    collect_rollout(agent, count=2)
    first = agent.update()

    collect_rollout(agent, count=2)
    second = agent.update()

    assert first["updates"] == 1.0
    assert second["updates"] == 2.0
    assert agent.update_count == 2


def test_terminal_rollout_can_update(agent):
    observation = [1.0, 2.0, 3.0, 4.0]
    action, log_probability, value = agent.select_action(observation)

    agent.remember(
        observation,
        action,
        1.0,
        value,
        log_probability,
        [2.0, 3.0, 4.0, 5.0],
        terminated=True,
    )

    assert agent.update() is not None


def test_truncated_rollout_can_update(agent):
    observation = [1.0, 2.0, 3.0, 4.0]
    action, log_probability, value = agent.select_action(observation)

    agent.remember(
        observation,
        action,
        1.0,
        value,
        log_probability,
        [2.0, 3.0, 4.0, 5.0],
        truncated=True,
    )

    assert agent.update() is not None


def test_reset_rollout(agent):
    collect_rollout(agent)

    agent.reset_rollout()

    assert len(agent.rollout_buffer) == 0
    assert agent.update_count == 0


def test_failed_update_preserves_rollout_and_parameters(agent):
    collect_rollout(agent)

    original_parameters = [
        parameter.detach().clone()
        for parameter in agent.network.parameters()
    ]

    original_optimizer_state = copy.deepcopy(agent.optimizer.state_dict())
    original_update_count = agent.update_count

    def corrupt_optimizer_step():
        with torch.no_grad():
            next(agent.network.parameters()).fill_(float("nan"))

    agent.optimizer.step = corrupt_optimizer_step

    with pytest.raises(ValueError, match="non-finite parameters"):
        agent.update()

    assert len(agent.rollout_buffer) == 4
    assert agent.update_count == original_update_count

    for original, current in zip(
        original_parameters,
        agent.network.parameters(),
    ):
        assert torch.equal(original, current)

    assert agent.optimizer.state_dict() == original_optimizer_state


def test_failed_update_can_be_retried(agent):
    collect_rollout(agent)

    original_step = agent.optimizer.step

    def failing_step(*args, **kwargs):
        raise RuntimeError("Simulated optimizer failure.")

    agent.optimizer.step = failing_step

    with pytest.raises(RuntimeError, match="Simulated"):
        agent.update()

    assert len(agent.rollout_buffer) == 4
    assert agent.update_count == 0

    agent.optimizer.step = original_step

    metrics = agent.update()

    assert metrics is not None
    assert agent.update_count == 1
    assert len(agent.rollout_buffer) == 0


def test_no_gradient_clipping_configuration():
    model = A2C(
        4,
        2,
        hidden_dims=(16,),
        gradient_clip=None,
        seed=42,
    )

    collect_rollout(model, count=2)

    metrics = model.update()

    assert metrics is not None
    assert torch.isfinite(torch.tensor(metrics["gradient_norm"]))


def test_network_training_mode_restored_after_action(agent):
    agent.network.train()

    agent.select_action([1.0, 2.0, 3.0, 4.0])

    assert agent.network.training


def test_network_training_mode_restored_after_update(agent):
    collect_rollout(agent)

    agent.network.eval()
    agent.update()

    assert not agent.network.training
