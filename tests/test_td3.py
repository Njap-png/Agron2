import copy

import pytest
import torch

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.td3 import TD3


def make_td3(**kwargs):
    defaults = {
        "observation_dim": 4,
        "action_dim": 2,
        "hidden_dims": (16, 16),
        "batch_size": 2,
        "replay_capacity": 16,
        "policy_delay": 2,
        "seed": 42,
        "device": "cpu",
    }
    defaults.update(kwargs)
    return TD3(**defaults)


@pytest.fixture
def agent():
    return make_td3()


def collect_transitions(agent, count=4):
    for index in range(count):
        agent.remember(
            state=[float(index), 0.1, 0.2, 0.3],
            action=[0.1, -0.1],
            reward=1.0,
            next_state=[float(index + 1), 0.2, 0.3, 0.4],
            terminated=index == count - 1,
        )


def parameters_changed(before, network):
    return any(
        not torch.equal(old, current)
        for old, current in zip(before, network.parameters())
    )


def parameters_unchanged(before, network):
    return all(
        torch.equal(old, current)
        for old, current in zip(before, network.parameters())
    )


def test_td3_implements_base_learning_interface():
    assert isinstance(TD3(), BaseLearningAlgorithmInterface)


def test_td3_can_be_created_without_configuration():
    algorithm = TD3()
    assert not algorithm.is_configured


def test_td3_requires_configuration_before_action_selection():
    algorithm = TD3()

    with pytest.raises(RuntimeError):
        algorithm.select_action([0.0] * 4)


def test_td3_configures_all_networks(agent):
    assert agent.is_configured
    assert agent.observation_dim == 4
    assert agent.action_dim == 2
    assert agent.actor is not None
    assert agent.critic is not None
    assert agent.critic2 is not None
    assert agent.target_actor is not None
    assert agent.target_critic is not None
    assert agent.target_critic2 is not None


def test_td3_requires_both_dimensions():
    with pytest.raises(ValueError):
        TD3(observation_dim=4)


def test_td3_rejects_reconfiguration(agent):
    with pytest.raises(RuntimeError):
        agent.configure(4, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"policy_delay": 0},
        {"policy_delay": -1},
        {"target_policy_noise": -0.1},
        {"target_noise_clip": -0.1},
    ],
)
def test_td3_rejects_invalid_td3_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        TD3(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"policy_delay": True},
        {"target_policy_noise": True},
        {"target_noise_clip": True},
    ],
)
def test_td3_rejects_boolean_td3_configuration(kwargs):
    with pytest.raises(TypeError):
        TD3(**kwargs)


def test_td3_critics_are_independent(agent):
    assert agent.critic is not agent.critic2
    assert agent.critic_optimizer is not agent.critic2_optimizer

    first_parameters = list(agent.critic.parameters())
    second_parameters = list(agent.critic2.parameters())

    assert len(first_parameters) == len(second_parameters)

    assert all(
        first.data_ptr() != second.data_ptr()
        for first, second in zip(first_parameters, second_parameters)
    )


def test_online_and_target_networks_start_identical(agent):
    for online, target in (
        (agent.actor, agent.target_actor),
        (agent.critic, agent.target_critic),
        (agent.critic2, agent.target_critic2),
    ):
        for online_parameter, target_parameter in zip(
            online.parameters(), target.parameters()
        ):
            assert torch.equal(online_parameter, target_parameter)


def test_all_target_network_parameters_are_frozen(agent):
    for network in (
        agent.target_actor,
        agent.target_critic,
        agent.target_critic2,
    ):
        assert all(not parameter.requires_grad for parameter in network.parameters())


def test_select_action_returns_bounded_continuous_vector(agent):
    action = agent.select_action(
        [0.1, 0.2, 0.3, 0.4],
        explore=False,
    )

    assert isinstance(action, list)
    assert len(action) == 2
    assert all(-1.0 <= value <= 1.0 for value in action)


def test_seeded_exploration_is_reproducible():
    first = make_td3(seed=42)
    second = make_td3(seed=42)

    observation = [0.1, 0.2, 0.3, 0.4]

    assert first.select_action(observation) == second.select_action(observation)


def test_remember_stores_transition(agent):
    agent.remember(
        [0.0] * 4,
        [0.1, -0.1],
        1.0,
        [1.0] * 4,
    )

    assert len(agent.replay_buffer) == 1


def test_remember_rejects_action_outside_bounds(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0] * 4,
            [2.0, 0.0],
            1.0,
            [1.0] * 4,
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


def test_first_update_trains_both_critics_but_not_actor_or_targets(agent):
    collect_transitions(agent)

    actor_before = copy.deepcopy(agent.actor.state_dict())
    target_actor_before = copy.deepcopy(agent.target_actor.state_dict())
    target_critic1_before = copy.deepcopy(agent.target_critic.state_dict())
    target_critic2_before = copy.deepcopy(agent.target_critic2.state_dict())
    critic1_before = copy.deepcopy(agent.critic.state_dict())
    critic2_before = copy.deepcopy(agent.critic2.state_dict())

    metrics = agent.train_step()

    assert metrics is not None
    assert metrics["actor_updated"] == 0.0
    assert agent.update_count == 1

    assert all(
        torch.equal(value, actor_before[name])
        for name, value in agent.actor.state_dict().items()
    )

    assert all(
        torch.equal(value, target_actor_before[name])
        for name, value in agent.target_actor.state_dict().items()
    )

    assert all(
        torch.equal(value, target_critic1_before[name])
        for name, value in agent.target_critic.state_dict().items()
    )

    assert all(
        torch.equal(value, target_critic2_before[name])
        for name, value in agent.target_critic2.state_dict().items()
    )

    assert any(
        not torch.equal(value, critic1_before[name])
        for name, value in agent.critic.state_dict().items()
    )

    assert any(
        not torch.equal(value, critic2_before[name])
        for name, value in agent.critic2.state_dict().items()
    )


def test_second_update_changes_actor_and_all_target_networks(agent):
    collect_transitions(agent)

    actor_before = copy.deepcopy(agent.actor.state_dict())
    target_actor_before = copy.deepcopy(agent.target_actor.state_dict())
    target_critic1_before = copy.deepcopy(agent.target_critic.state_dict())
    target_critic2_before = copy.deepcopy(agent.target_critic2.state_dict())

    agent.train_step()
    metrics = agent.train_step()

    assert metrics is not None
    assert metrics["actor_updated"] == 1.0
    assert agent.update_count == 2

    assert any(
        not torch.equal(value, actor_before[name])
        for name, value in agent.actor.state_dict().items()
    )

    assert any(
        not torch.equal(value, target_actor_before[name])
        for name, value in agent.target_actor.state_dict().items()
    )

    assert any(
        not torch.equal(value, target_critic1_before[name])
        for name, value in agent.target_critic.state_dict().items()
    )

    assert any(
        not torch.equal(value, target_critic2_before[name])
        for name, value in agent.target_critic2.state_dict().items()
    )


def test_td3_returns_finite_metrics(agent):
    collect_transitions(agent)

    metrics = agent.train_step()

    expected_keys = {
        "actor_loss",
        "critic1_loss",
        "critic2_loss",
        "critic_loss",
        "mean_q1",
        "mean_q2",
        "mean_target_q",
        "critic1_gradient_norm",
        "critic2_gradient_norm",
        "actor_gradient_norm",
        "actor_updated",
        "transitions",
        "updates",
    }

    assert metrics is not None
    assert set(metrics) == expected_keys
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_soft_update_targets_updates_all_three_networks(agent):
    with torch.no_grad():
        for network in (
            agent.actor,
            agent.critic,
            agent.critic2,
        ):
            for parameter in network.parameters():
                parameter.fill_(2.0)

        for network in (
            agent.target_actor,
            agent.target_critic,
            agent.target_critic2,
        ):
            for parameter in network.parameters():
                parameter.zero_()

    agent.soft_update_targets(tau=0.25)

    for network in (
        agent.target_actor,
        agent.target_critic,
        agent.target_critic2,
    ):
        for parameter in network.parameters():
            assert torch.allclose(
                parameter,
                torch.full_like(parameter, 0.5),
            )


def test_soft_update_rejects_invalid_tau(agent):
    with pytest.raises(ValueError):
        agent.soft_update_targets(tau=1.1)

    with pytest.raises(ValueError):
        agent.soft_update_targets(tau=0.0)


def capture_smoothed_target_actions(
    agent, monkeypatch, actor_output, noise_values=(2.0, 2.0)
):
    captured_actions = []

    def target_actor_forward(states):
        action = torch.tensor(
            actor_output,
            dtype=states.dtype,
            device=states.device,
        )
        return action.unsqueeze(0).expand(states.shape[0], -1).clone()

    def capture_critic_forward(states, actions):
        captured_actions.append(actions.detach().clone())
        return torch.zeros(
            (states.shape[0],),
            dtype=states.dtype,
            device=states.device,
        )

    def oversized_noise(shape, *, generator=None, device=None, dtype=None):
        values = torch.tensor(noise_values, device=device, dtype=dtype)
        return values.unsqueeze(0).expand(shape).clone()

    monkeypatch.setattr(agent.target_actor, "forward", target_actor_forward)
    monkeypatch.setattr(agent.target_critic, "forward", capture_critic_forward)
    monkeypatch.setattr(agent.target_critic2, "forward", capture_critic_forward)
    monkeypatch.setattr(torch, "randn", oversized_noise)

    collect_transitions(agent)
    metrics = agent.train_step()

    assert metrics is not None
    assert len(captured_actions) == 2
    assert torch.equal(captured_actions[0], captured_actions[1])

    return captured_actions[0]


def test_target_policy_noise_is_clipped(monkeypatch):
    agent = make_td3(
        target_policy_noise=1.0,
        target_noise_clip=0.25,
    )

    actions = capture_smoothed_target_actions(
        agent,
        monkeypatch,
        actor_output=[0.0, 0.0],
    )

    expected = torch.tensor([[0.25, 0.25], [0.25, 0.25]])
    assert torch.allclose(actions, expected)


def test_smoothed_target_actions_respect_actor_bounds(monkeypatch):
    agent = make_td3(
        target_policy_noise=1.0,
        target_noise_clip=0.25,
    )

    actions = capture_smoothed_target_actions(
        agent,
        monkeypatch,
        actor_output=[0.9, -0.9],
        noise_values=(2.0, -2.0),
    )

    expected = torch.tensor([[1.0, -1.0], [1.0, -1.0]])
    assert torch.allclose(actions, expected)
    assert torch.all(actions <= agent.target_actor.action_high)
    assert torch.all(actions >= agent.target_actor.action_low)


def test_target_bootstrap_uses_minimum_target_critic():
    agent = make_td3(
        batch_size=2,
        gamma=0.99,
        target_policy_noise=0.0,
        policy_delay=2,
    )

    with torch.no_grad():
        for parameter in agent.target_actor.parameters():
            parameter.zero_()

        for parameter in agent.target_critic.parameters():
            parameter.zero_()

        for parameter in agent.target_critic2.parameters():
            parameter.zero_()

        agent.target_critic.network[-1].bias.fill_(2.0)
        agent.target_critic2.network[-1].bias.fill_(3.0)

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

    assert metrics is not None
    assert metrics["mean_target_q"] == pytest.approx(1.99, abs=1e-5)


def test_target_networks_remain_frozen_after_training(agent):
    collect_transitions(agent)
    agent.train_step()
    agent.train_step()

    for network in (
        agent.target_actor,
        agent.target_critic,
        agent.target_critic2,
    ):
        assert all(not parameter.requires_grad for parameter in network.parameters())


def test_training_modes_are_restored(agent):
    collect_transitions(agent)

    agent.actor.eval()
    agent.critic.train()
    agent.critic2.eval()
    agent.target_actor.train()
    agent.target_critic.eval()
    agent.target_critic2.train()

    agent.train_step()

    assert not agent.actor.training
    assert agent.critic.training
    assert not agent.critic2.training
    assert agent.target_actor.training
    assert not agent.target_critic.training
    assert agent.target_critic2.training


def test_update_is_alias_for_train_step(agent):
    collect_transitions(agent)

    metrics = agent.update()

    assert metrics is not None
    assert metrics["updates"] == 1.0


def test_failed_actor_update_rolls_back_all_networks_and_count(monkeypatch):
    agent = make_td3(policy_delay=1)
    collect_transitions(agent)

    networks = (
        agent.actor,
        agent.critic,
        agent.critic2,
        agent.target_actor,
        agent.target_critic,
        agent.target_critic2,
    )
    before = [copy.deepcopy(network.state_dict()) for network in networks]

    def fail_step(*args, **kwargs):
        raise RuntimeError("Simulated actor optimizer failure")

    monkeypatch.setattr(agent.actor_optimizer, "step", fail_step)

    with pytest.raises(RuntimeError, match="Simulated actor optimizer failure"):
        agent.train_step()

    for network, state in zip(networks, before):
        for name, value in network.state_dict().items():
            assert torch.equal(value, state[name])

    assert agent.update_count == 0


def test_critic_requires_grad_flags_are_restored(agent):
    collect_transitions(agent)

    first_parameters = list(agent.critic.parameters())
    second_parameters = list(agent.critic2.parameters())

    first_parameters[0].requires_grad_(False)
    second_parameters[-1].requires_grad_(False)

    agent.train_step()
    agent.train_step()

    assert not first_parameters[0].requires_grad
    assert not second_parameters[-1].requires_grad

    assert all(parameter.requires_grad for parameter in first_parameters[1:])
    assert all(parameter.requires_grad for parameter in second_parameters[:-1])
