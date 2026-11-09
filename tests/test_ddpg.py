import copy

import pytest
import torch

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.ddpg import DDPG


def make_ddpg(**kwargs):
    defaults = {
        "observation_dim": 4,
        "action_dim": 2,
        "hidden_dims": (16, 16),
        "batch_size": 2,
        "replay_capacity": 16,
        "seed": 42,
        "device": "cpu",
    }
    defaults.update(kwargs)
    return DDPG(**defaults)


@pytest.fixture
def agent():
    return make_ddpg()


def collect_transitions(agent, count=4):
    for index in range(count):
        agent.remember(
            state=[float(index), 0.1, 0.2, 0.3],
            action=[0.1, -0.1],
            reward=1.0,
            next_state=[float(index + 1), 0.2, 0.3, 0.4],
            terminated=index == count - 1,
        )


def test_ddpg_implements_base_learning_interface():
    assert isinstance(DDPG(), BaseLearningAlgorithmInterface)


def test_ddpg_can_be_created_without_configuration():
    algorithm = DDPG()
    assert not algorithm.is_configured


def test_ddpg_requires_configuration_before_action_selection():
    algorithm = DDPG()

    with pytest.raises(RuntimeError):
        algorithm.select_action([0.0] * 4)


def test_ddpg_configures_networks(agent):
    assert agent.is_configured
    assert agent.observation_dim == 4
    assert agent.action_dim == 2
    assert agent.actor is not None
    assert agent.critic is not None
    assert agent.target_actor is not None
    assert agent.target_critic is not None


def test_ddpg_requires_both_dimensions():
    with pytest.raises(ValueError):
        DDPG(observation_dim=4)


def test_ddpg_rejects_reconfiguration(agent):
    with pytest.raises(RuntimeError):
        agent.configure(4, 2)


def test_online_and_target_networks_start_identical(agent):
    for online, target in (
        (agent.actor, agent.target_actor),
        (agent.critic, agent.target_critic),
    ):
        for online_parameter, target_parameter in zip(
            online.parameters(), target.parameters()
        ):
            assert torch.equal(online_parameter, target_parameter)


def test_target_network_parameters_are_frozen(agent):
    assert all(not p.requires_grad for p in agent.target_actor.parameters())
    assert all(not p.requires_grad for p in agent.target_critic.parameters())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"actor_learning_rate": 0},
        {"actor_learning_rate": -0.1},
        {"critic_learning_rate": 0},
        {"critic_learning_rate": float("nan")},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"tau": 0},
        {"tau": 1.1},
        {"noise_std": -0.1},
        {"replay_capacity": 0},
        {"batch_size": 0},
        {"gradient_clip": 0},
        {"gradient_clip": -1},
        {"hidden_dims": ()},
        {"hidden_dims": (16, 0)},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        DDPG(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"actor_learning_rate": True},
        {"critic_learning_rate": True},
        {"gamma": True},
        {"tau": True},
        {"noise_std": True},
        {"batch_size": True},
        {"replay_capacity": True},
        {"gradient_clip": True},
        {"hidden_dims": (True, 16)},
    ],
)
def test_rejects_boolean_configuration_values(kwargs):
    with pytest.raises(TypeError):
        DDPG(**kwargs)


def test_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        DDPG(observation_dim=0, action_dim=2)

    with pytest.raises(TypeError):
        DDPG(observation_dim=True, action_dim=2)


def test_rejects_unavailable_cuda():
    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            DDPG(device="cuda")


def test_select_action_returns_continuous_vector(agent):
    action = agent.select_action([0.1, 0.2, 0.3, 0.4])

    assert isinstance(action, list)
    assert len(action) == 2
    assert all(isinstance(value, float) for value in action)


def test_select_action_respects_action_bounds(agent):
    for _ in range(20):
        action = agent.select_action(
            [0.1, 0.2, 0.3, 0.4],
            explore=True,
        )
        assert all(-1.0 <= value <= 1.0 for value in action)


def test_select_action_respects_custom_action_bounds():
    model = make_ddpg(
        action_low=[-2.0, 0.0],
        action_high=[2.0, 5.0],
    )

    for _ in range(10):
        action = model.select_action([0.0] * 4)

        assert -2.0 <= action[0] <= 2.0
        assert 0.0 <= action[1] <= 5.0


def test_predict_is_deterministic(agent):
    observation = [0.1, 0.2, 0.3, 0.4]

    assert agent.predict(observation) == agent.predict(observation)


def test_exploration_noise_is_seeded():
    first = make_ddpg(seed=42)
    second = make_ddpg(seed=42)

    observation = [0.1, 0.2, 0.3, 0.4]

    assert first.select_action(observation) == second.select_action(observation)


def test_select_action_without_exploration_is_deterministic(agent):
    observation = [0.1, 0.2, 0.3, 0.4]

    first = agent.select_action(observation, explore=False)
    second = agent.select_action(observation, explore=False)

    assert first == second


def test_rejects_invalid_explore_flag(agent):
    with pytest.raises(TypeError):
        agent.select_action([0.0] * 4, explore=1)


def test_rejects_invalid_noise_std(agent):
    with pytest.raises(ValueError):
        agent.select_action([0.0] * 4, noise_std=-1.0)


def test_rejects_invalid_observation_shape(agent):
    with pytest.raises(ValueError):
        agent.select_action([0.0, 1.0])


def test_rejects_non_finite_observation(agent):
    with pytest.raises(ValueError):
        agent.select_action([0.0, float("nan"), 0.0, 0.0])


def test_remember_stores_transition(agent):
    agent.remember(
        [0.0] * 4,
        [0.1, -0.1],
        1.0,
        [1.0] * 4,
    )

    assert len(agent.replay_buffer) == 1


def test_remember_accepts_terminal_transition(agent):
    agent.remember(
        [0.0] * 4,
        [0.1, -0.1],
        1.0,
        [1.0] * 4,
        terminated=True,
    )

    assert len(agent.replay_buffer) == 1


def test_remember_accepts_truncated_transition(agent):
    agent.remember(
        [0.0] * 4,
        [0.1, -0.1],
        1.0,
        [1.0] * 4,
        truncated=True,
    )

    assert len(agent.replay_buffer) == 1


def test_remember_rejects_both_terminal_flags(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0] * 4,
            [0.1, -0.1],
            1.0,
            [1.0] * 4,
            terminated=True,
            truncated=True,
        )


def test_remember_rejects_action_outside_bounds(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0] * 4,
            [2.0, 0.0],
            1.0,
            [1.0] * 4,
        )


def test_remember_rejects_wrong_action_dimension(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0] * 4,
            [0.1],
            1.0,
            [1.0] * 4,
        )


def test_remember_rejects_non_finite_reward(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0] * 4,
            [0.1, -0.1],
            float("nan"),
            [1.0] * 4,
        )


def test_remember_rejects_invalid_state(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0, 0.0],
            [0.1, -0.1],
            1.0,
            [1.0] * 4,
        )


def test_remember_rejects_non_boolean_terminal_flags(agent):
    with pytest.raises(TypeError):
        agent.remember(
            [0.0] * 4,
            [0.1, -0.1],
            1.0,
            [1.0] * 4,
            terminated=1,
        )


def test_train_step_waits_for_full_batch(agent):
    agent.remember(
        [0.0] * 4,
        [0.1, -0.1],
        1.0,
        [1.0] * 4,
    )

    assert agent.train_step() is None
    assert agent.update_count == 0


def test_train_step_returns_finite_metrics(agent):
    collect_transitions(agent)

    metrics = agent.train_step()

    assert metrics is not None

    expected_keys = {
        "actor_loss",
        "critic_loss",
        "mean_q",
        "mean_target_q",
        "actor_gradient_norm",
        "critic_gradient_norm",
        "transitions",
        "updates",
    }

    assert set(metrics) == expected_keys
    assert all(torch.isfinite(torch.tensor(v)).item() for v in metrics.values())
    assert metrics["transitions"] == 2.0
    assert metrics["updates"] == 1.0


def test_train_step_updates_actor_and_critic(agent):
    collect_transitions(agent)

    actor_before = [
        parameter.detach().clone()
        for parameter in agent.actor.parameters()
    ]
    critic_before = [
        parameter.detach().clone()
        for parameter in agent.critic.parameters()
    ]

    agent.train_step()

    assert any(
        not torch.equal(before, after)
        for before, after in zip(actor_before, agent.actor.parameters())
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(critic_before, agent.critic.parameters())
    )


def test_train_step_updates_target_networks(agent):
    collect_transitions(agent)

    actor_target_before = [
        parameter.detach().clone()
        for parameter in agent.target_actor.parameters()
    ]
    critic_target_before = [
        parameter.detach().clone()
        for parameter in agent.target_critic.parameters()
    ]

    agent.train_step()

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            actor_target_before, agent.target_actor.parameters()
        )
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            critic_target_before, agent.target_critic.parameters()
        )
    )


def test_soft_update_targets_uses_polyak_averaging(agent):
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.fill_(2.0)

        for parameter in agent.target_actor.parameters():
            parameter.zero_()

    agent.soft_update_targets(tau=0.25)

    for parameter in agent.target_actor.parameters():
        assert torch.allclose(parameter, torch.full_like(parameter, 0.5))


def test_soft_update_rejects_invalid_tau(agent):
    with pytest.raises(ValueError):
        agent.soft_update_targets(tau=1.1)

    with pytest.raises(ValueError):
        agent.soft_update_targets(tau=0.0)


def test_update_is_alias_for_train_step(agent):
    collect_transitions(agent)

    metrics = agent.update()

    assert metrics is not None
    assert metrics["updates"] == 1.0


def test_target_bootstrap_distinguishes_terminated_and_truncated():
    agent = make_ddpg(batch_size=2, gamma=0.99)

    with torch.no_grad():
        for parameter in agent.target_actor.parameters():
            parameter.zero_()

        for parameter in agent.target_critic.parameters():
            parameter.zero_()

        agent.target_critic.network[-1].bias.fill_(2.0)

    agent.remember(
        [0.1, 0.2, 0.3, 0.4],
        [0.0, 0.0],
        1.0,
        [0.2, 0.3, 0.4, 0.5],
        terminated=True,
    )

    agent.remember(
        [0.2, 0.3, 0.4, 0.5],
        [0.0, 0.0],
        1.0,
        [0.3, 0.4, 0.5, 0.6],
        truncated=True,
    )

    metrics = agent.train_step()

    expected = 1.99
    assert metrics is not None
    assert metrics["mean_target_q"] == pytest.approx(expected, abs=1e-5)


def test_target_networks_remain_frozen_after_training(agent):
    collect_transitions(agent)
    agent.train_step()

    assert all(not p.requires_grad for p in agent.target_actor.parameters())
    assert all(not p.requires_grad for p in agent.target_critic.parameters())


def test_training_modes_are_restored(agent):
    collect_transitions(agent)

    agent.actor.eval()
    agent.critic.train()
    agent.target_actor.train()
    agent.target_critic.eval()

    agent.train_step()

    assert not agent.actor.training
    assert agent.critic.training
    assert agent.target_actor.training
    assert not agent.target_critic.training


def test_failed_training_restores_parameters_and_update_count(agent, monkeypatch):
    collect_transitions(agent)

    actor_before = copy.deepcopy(agent.actor.state_dict())
    critic_before = copy.deepcopy(agent.critic.state_dict())
    actor_target_before = copy.deepcopy(agent.target_actor.state_dict())
    critic_target_before = copy.deepcopy(agent.target_critic.state_dict())

    def fail_step(*args, **kwargs):
        raise RuntimeError("Simulated actor optimizer failure")

    monkeypatch.setattr(agent.actor_optimizer, "step", fail_step)

    with pytest.raises(RuntimeError, match="Simulated actor optimizer failure"):
        agent.train_step()

    for name, value in agent.actor.state_dict().items():
        assert torch.equal(value, actor_before[name])

    for name, value in agent.critic.state_dict().items():
        assert torch.equal(value, critic_before[name])

    for name, value in agent.target_actor.state_dict().items():
        assert torch.equal(value, actor_target_before[name])

    for name, value in agent.target_critic.state_dict().items():
        assert torch.equal(value, critic_target_before[name])

    assert agent.update_count == 0


def test_critic_frozen_parameters_are_restored_after_training(agent):
    collect_transitions(agent)

    parameters = list(agent.critic.parameters())
    parameters[0].requires_grad_(False)

    agent.train_step()

    assert not parameters[0].requires_grad
    assert all(parameter.requires_grad for parameter in parameters[1:])
