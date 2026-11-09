import copy

import pytest
import torch

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.sac import SAC


def make_sac(**kwargs):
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
    return SAC(**defaults)


@pytest.fixture
def agent():
    return make_sac()


def collect_transitions(model, count=4):
    for index in range(count):
        model.remember(
            state=[float(index), 0.1, 0.2, 0.3],
            action=[0.1, -0.1],
            reward=1.0,
            next_state=[float(index + 1), 0.2, 0.3, 0.4],
            terminated=index == count - 1,
        )


def test_sac_implements_base_learning_interface():
    assert isinstance(SAC(), BaseLearningAlgorithmInterface)


def test_sac_can_be_created_without_configuration():
    model = SAC()
    assert not model.is_configured


def test_sac_requires_configuration_before_action_selection():
    with pytest.raises(RuntimeError):
        SAC().select_action([0.0] * 4)


def test_sac_configures_all_networks(agent):
    assert agent.is_configured
    assert agent.observation_dim == 4
    assert agent.action_dim == 2

    assert agent.actor is not None
    assert agent.critic1 is not None
    assert agent.critic2 is not None
    assert agent.target_critic1 is not None
    assert agent.target_critic2 is not None


def test_sac_requires_both_dimensions():
    with pytest.raises(ValueError):
        SAC(observation_dim=4)


def test_sac_rejects_reconfiguration(agent):
    with pytest.raises(RuntimeError):
        agent.configure(4, 2)


def test_target_critics_start_identical_to_online_critics(agent):
    for online, target in (
        (agent.critic1, agent.target_critic1),
        (agent.critic2, agent.target_critic2),
    ):
        for online_parameter, target_parameter in zip(
            online.parameters(), target.parameters()
        ):
            assert torch.equal(online_parameter, target_parameter)


def test_target_critics_are_frozen(agent):
    assert all(not p.requires_grad for p in agent.target_critic1.parameters())
    assert all(not p.requires_grad for p in agent.target_critic2.parameters())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"actor_learning_rate": 0},
        {"actor_learning_rate": -0.1},
        {"critic_learning_rate": 0},
        {"alpha_learning_rate": 0},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"tau": 0},
        {"tau": 1.1},
        {"initial_alpha": 0},
        {"initial_alpha": -0.1},
        {"replay_capacity": 0},
        {"batch_size": 0},
        {"gradient_clip": 0},
        {"gradient_clip": -1},
        {"hidden_dims": ()},
        {"hidden_dims": (16, 0)},
        {"target_entropy": float("nan")},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        SAC(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"actor_learning_rate": True},
        {"critic_learning_rate": True},
        {"alpha_learning_rate": True},
        {"gamma": True},
        {"tau": True},
        {"initial_alpha": True},
        {"batch_size": True},
        {"replay_capacity": True},
        {"gradient_clip": True},
        {"hidden_dims": (True, 16)},
        {"target_entropy": True},
        {"automatic_entropy_tuning": 1},
    ],
)
def test_rejects_boolean_configuration_values(kwargs):
    with pytest.raises(TypeError):
        SAC(**kwargs)


def test_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        SAC(observation_dim=0, action_dim=2)

    with pytest.raises(TypeError):
        SAC(observation_dim=True, action_dim=2)


def test_rejects_unavailable_cuda():
    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            SAC(device="cuda")


def test_default_target_entropy_is_negative_action_dimension(agent):
    assert agent.target_entropy == -2.0


def test_custom_target_entropy_is_preserved():
    model = make_sac(target_entropy=-1.5)
    assert model.target_entropy == -1.5


def test_initial_alpha_is_positive(agent):
    assert agent.alpha == pytest.approx(0.2)


def test_automatic_entropy_tuning_creates_optimizer(agent):
    assert agent.log_alpha is not None
    assert agent.alpha_optimizer is not None
    assert agent.log_alpha.requires_grad


def test_fixed_entropy_mode_does_not_create_temperature_optimizer():
    model = make_sac(
        automatic_entropy_tuning=False,
        initial_alpha=0.35,
    )

    assert model.log_alpha is None
    assert model.alpha_optimizer is None
    assert model.alpha == pytest.approx(0.35)


def test_select_action_returns_continuous_vector(agent):
    action = agent.select_action([0.1, 0.2, 0.3, 0.4])

    assert isinstance(action, list)
    assert len(action) == 2
    assert all(isinstance(value, float) for value in action)


def test_select_action_respects_action_bounds(agent):
    for _ in range(20):
        action = agent.select_action([0.1, 0.2, 0.3, 0.4])
        assert all(-1.0 <= value <= 1.0 for value in action)


def test_select_action_respects_custom_action_bounds():
    model = make_sac(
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


def test_exploratory_actions_are_stochastic(agent):
    observation = [0.0, 0.0, 0.0, 0.0]

    actions = [
        agent.select_action(observation, explore=True)
        for _ in range(5)
    ]

    assert any(action != actions[0] for action in actions[1:])


def test_select_action_rejects_invalid_explore_flag(agent):
    with pytest.raises(TypeError):
        agent.select_action([0.0] * 4, explore=1)


def test_remember_stores_transitions(agent):
    agent.remember(
        [0.0] * 4,
        [0.1, -0.1],
        1.0,
        [0.1] * 4,
    )

    assert len(agent.replay_buffer) == 1


def test_remember_rejects_out_of_bounds_actions(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0] * 4,
            [2.0, 0.0],
            1.0,
            [0.1] * 4,
        )


def test_remember_rejects_non_finite_rewards(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0] * 4,
            [0.0, 0.0],
            float("nan"),
            [0.1] * 4,
        )


def test_remember_rejects_conflicting_terminal_flags(agent):
    with pytest.raises(ValueError):
        agent.remember(
            [0.0] * 4,
            [0.0, 0.0],
            1.0,
            [0.1] * 4,
            terminated=True,
            truncated=True,
        )


def test_train_step_waits_for_enough_transitions(agent):
    collect_transitions(agent, count=1)

    assert agent.train_step() is None
    assert agent.update_count == 0


def test_train_step_updates_all_learning_components(agent):
    collect_transitions(agent)

    actor_before = copy.deepcopy(agent.actor.state_dict())
    critic1_before = copy.deepcopy(agent.critic1.state_dict())
    critic2_before = copy.deepcopy(agent.critic2.state_dict())
    alpha_before = agent.alpha

    metrics = agent.train_step()

    assert metrics is not None
    assert agent.update_count == 1

    assert metrics["transitions"] == 2.0
    assert metrics["updates"] == 1.0

    assert metrics["alpha"] > 0
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())

    assert any(
        not torch.equal(actor_before[key], value)
        for key, value in agent.actor.state_dict().items()
    )

    assert any(
        not torch.equal(critic1_before[key], value)
        for key, value in agent.critic1.state_dict().items()
    )

    assert any(
        not torch.equal(critic2_before[key], value)
        for key, value in agent.critic2.state_dict().items()
    )

    assert agent.alpha != pytest.approx(alpha_before)


def test_train_step_updates_fixed_temperature_mode():
    model = make_sac(automatic_entropy_tuning=False)
    collect_transitions(model)

    metrics = model.train_step()

    assert metrics is not None
    assert metrics["alpha"] == pytest.approx(0.2)
    assert metrics["alpha_loss"] == 0.0


def test_train_step_updates_target_critics(agent):
    collect_transitions(agent)

    before1 = copy.deepcopy(agent.target_critic1.state_dict())
    before2 = copy.deepcopy(agent.target_critic2.state_dict())

    agent.train_step()

    assert any(
        not torch.equal(before1[key], value)
        for key, value in agent.target_critic1.state_dict().items()
    )

    assert any(
        not torch.equal(before2[key], value)
        for key, value in agent.target_critic2.state_dict().items()
    )


def test_target_critics_remain_frozen_after_training(agent):
    collect_transitions(agent)
    agent.train_step()

    assert all(not p.requires_grad for p in agent.target_critic1.parameters())
    assert all(not p.requires_grad for p in agent.target_critic2.parameters())


def test_soft_update_targets_accepts_custom_tau(agent):
    with torch.no_grad():
        for parameter in agent.critic1.parameters():
            parameter.add_(1.0)

    agent.soft_update_targets(tau=1.0)

    for online, target in (
        (agent.critic1, agent.target_critic1),
        (agent.critic2, agent.target_critic2),
    ):
        for online_parameter, target_parameter in zip(
            online.parameters(), target.parameters()
        ):
            assert torch.equal(online_parameter, target_parameter)


def test_soft_update_rejects_invalid_tau(agent):
    with pytest.raises(ValueError):
        agent.soft_update_targets(tau=0)

    with pytest.raises(ValueError):
        agent.soft_update_targets(tau=1.1)


def test_update_is_alias_for_train_step(agent):
    collect_transitions(agent)

    metrics = agent.update()

    assert metrics is not None
    assert agent.update_count == 1


def test_failed_actor_update_rolls_back_all_networks(agent, monkeypatch):
    collect_transitions(agent)

    networks = (
        agent.actor,
        agent.critic1,
        agent.critic2,
        agent.target_critic1,
        agent.target_critic2,
    )

    snapshots = [
        copy.deepcopy(network.state_dict())
        for network in networks
    ]
    alpha_before = agent.log_alpha.detach().clone()

    def fail_optimizer_step(*args, **kwargs):
        raise RuntimeError("Simulated actor optimizer failure.")

    monkeypatch.setattr(agent.actor_optimizer, "step", fail_optimizer_step)

    with pytest.raises(RuntimeError, match="Simulated actor optimizer failure"):
        agent.train_step()

    for network, snapshot in zip(networks, snapshots):
        for key, value in network.state_dict().items():
            assert torch.equal(value, snapshot[key])

    assert torch.equal(agent.log_alpha, alpha_before)
    assert agent.update_count == 0


def test_network_training_modes_are_restored(agent):
    collect_transitions(agent)

    agent.actor.eval()
    agent.critic1.eval()
    agent.critic2.train()
    agent.target_critic1.train()
    agent.target_critic2.eval()

    expected_modes = [
        network.training
        for network in (
            agent.actor,
            agent.critic1,
            agent.critic2,
            agent.target_critic1,
            agent.target_critic2,
        )
    ]

    agent.train_step()

    actual_modes = [
        network.training
        for network in (
            agent.actor,
            agent.critic1,
            agent.critic2,
            agent.target_critic1,
            agent.target_critic2,
        )
    ]

    assert actual_modes == expected_modes
