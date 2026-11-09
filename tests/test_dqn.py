import pytest
import torch

from core.learning.reinforcement.dqn import DQN
from core.learning.reinforcement.replay_buffer import ExperienceReplayBuffer
from core.learning.reinforcement.prioritized_replay_buffer import PrioritizedExperienceReplayBuffer
from core.interfaces import BaseLearningAlgorithmInterface


def make_dqn(**kwargs):
    defaults = {
        "observation_dim": 4,
        "action_dim": 2,
        "seed": 42,
    }
    defaults.update(kwargs)
    return DQN(**defaults)


def test_dqn_implements_base_learning_interface():
    assert isinstance(DQN(), BaseLearningAlgorithmInterface)


def test_dqn_can_be_created_without_configuration():
    algorithm = DQN()

    assert not algorithm.is_configured


def test_dqn_requires_configuration_before_action_selection():
    algorithm = DQN()

    with pytest.raises(RuntimeError):
        algorithm.choose_action([0.0, 0.0, 0.0, 0.0])


def test_dqn_configures_networks():
    algorithm = make_dqn()

    assert algorithm.is_configured
    assert algorithm.observation_dim == 4
    assert algorithm.action_dim == 2


def test_dqn_requires_both_dimensions():
    with pytest.raises(ValueError):
        DQN(observation_dim=4)


def test_dqn_rejects_reconfiguration():
    algorithm = make_dqn()

    with pytest.raises(RuntimeError):
        algorithm.configure(4, 2)


def test_dqn_online_and_target_networks_start_identical():
    algorithm = make_dqn()

    for online, target in zip(
        algorithm.online_network.parameters(),
        algorithm.target_network.parameters(),
    ):
        assert torch.equal(online, target)


def test_target_network_parameters_are_frozen():
    algorithm = make_dqn()

    assert all(
        not parameter.requires_grad
        for parameter in algorithm.target_network.parameters()
    )


def test_dqn_selects_valid_action():
    algorithm = make_dqn()

    action = algorithm.choose_action([0.0, 0.0, 0.0, 0.0])

    assert isinstance(action, int)
    assert 0 <= action < 2


def test_dqn_with_zero_epsilon_selects_best_action():
    algorithm = make_dqn(epsilon=0.0)

    with torch.no_grad():
        for parameter in algorithm.online_network.parameters():
            parameter.zero_()

        algorithm.online_network.network[-1].bias.copy_(
            torch.tensor([1.0, 5.0])
        )

    assert algorithm.choose_action([0.0, 0.0, 0.0, 0.0]) == 1


def test_dqn_with_zero_epsilon_has_zero_minimum():
    algorithm = make_dqn(epsilon=0.0)

    assert algorithm.min_epsilon == 0.0


def test_dqn_rejects_invalid_action():
    algorithm = make_dqn()

    with pytest.raises(ValueError):
        algorithm.remember(
            [0.0] * 4, 2, 1.0, [0.0] * 4
        )


def test_dqn_rejects_boolean_action():
    algorithm = make_dqn()

    with pytest.raises(TypeError):
        algorithm.remember(
            [0.0] * 4, True, 1.0, [0.0] * 4
        )


def test_dqn_rejects_invalid_observation_shape():
    algorithm = make_dqn()

    with pytest.raises(ValueError):
        algorithm.choose_action([0.0, 1.0])


def test_dqn_rejects_non_finite_observation():
    algorithm = make_dqn()

    with pytest.raises(ValueError):
        algorithm.choose_action([0.0, float("nan"), 0.0, 0.0])


def test_dqn_stores_transitions_in_replay_buffer():
    algorithm = make_dqn()

    algorithm.remember(
        [0.0] * 4,
        1,
        1.0,
        [1.0] * 4,
    )

    assert len(algorithm.replay_buffer) == 1


def test_dqn_does_not_train_before_batch_is_available():
    algorithm = make_dqn(batch_size=2)

    algorithm.remember([0.0] * 4, 0, 1.0, [1.0] * 4)

    assert algorithm.train_step() is None
    assert algorithm.update_count == 0


def test_dqn_training_returns_metrics():
    algorithm = make_dqn(batch_size=2)

    for index in range(2):
        algorithm.remember(
            [float(index)] * 4,
            index,
            1.0,
            [float(index + 1)] * 4,
            terminated=index == 1,
        )

    metrics = algorithm.train_step()

    assert metrics is not None
    assert metrics["loss"] >= 0.0
    assert metrics["gradient_norm"] >= 0.0
    assert metrics["updates"] == 1.0
    assert metrics["epsilon"] == algorithm.epsilon


def test_dqn_target_network_syncs_at_configured_interval():
    algorithm = make_dqn(
        batch_size=1,
        target_update_interval=1,
    )

    algorithm.remember([0.0] * 4, 0, 1.0, [1.0] * 4)

    algorithm.train_step()

    for online, target in zip(
        algorithm.online_network.parameters(),
        algorithm.target_network.parameters(),
    ):
        assert torch.equal(online, target)


def test_dqn_manual_target_sync():
    algorithm = make_dqn()

    with torch.no_grad():
        for parameter in algorithm.online_network.parameters():
            parameter.add_(1.0)

    algorithm.sync_target_network()

    for online, target in zip(
        algorithm.online_network.parameters(),
        algorithm.target_network.parameters(),
    ):
        assert torch.equal(online, target)


def test_dqn_terminal_transition_does_not_bootstrap():
    algorithm = make_dqn(
        batch_size=1,
        discount_factor=0.9,
        target_update_interval=100,
    )

    with torch.no_grad():
        for parameter in algorithm.online_network.parameters():
            parameter.zero_()

        for parameter in algorithm.target_network.parameters():
            parameter.zero_()

        algorithm.target_network.network[-1].bias.fill_(5.0)

    algorithm.remember(
        [0.0] * 4,
        0,
        1.0,
        [1.0] * 4,
        terminated=True,
    )

    metrics = algorithm.train_step()

    assert metrics["mean_target"] == pytest.approx(1.0)


def test_dqn_truncated_transition_bootstraps():
    algorithm = make_dqn(
        batch_size=1,
        discount_factor=0.9,
        target_update_interval=100,
    )

    with torch.no_grad():
        for parameter in algorithm.online_network.parameters():
            parameter.zero_()

        for parameter in algorithm.target_network.parameters():
            parameter.zero_()

        algorithm.target_network.network[-1].bias.fill_(5.0)

    algorithm.remember(
        [0.0] * 4,
        0,
        1.0,
        [1.0] * 4,
        terminated=False,
        truncated=True,
    )

    metrics = algorithm.train_step()

    assert metrics["mean_target"] == pytest.approx(5.5)


def test_dqn_epsilon_decay_respects_minimum():
    algorithm = make_dqn(
        epsilon=0.5,
        epsilon_decay=0.5,
        min_epsilon=0.2,
    )

    assert algorithm.decay_epsilon() == pytest.approx(0.25)
    assert algorithm.decay_epsilon() == pytest.approx(0.2)
    assert algorithm.decay_epsilon() == pytest.approx(0.2)


def test_dqn_rejects_minimum_epsilon_above_epsilon():
    with pytest.raises(ValueError):
        make_dqn(epsilon=0.2, min_epsilon=0.3)


def test_dqn_rejects_invalid_batch_size():
    algorithm = make_dqn()

    with pytest.raises(ValueError):
        algorithm.train_step(batch_size=0)


def test_dqn_rejects_invalid_target_update_interval():
    with pytest.raises(ValueError):
        DQN(target_update_interval=0)


def test_dqn_seeded_action_selection_is_reproducible():
    first = make_dqn(epsilon=1.0, seed=123)
    second = make_dqn(epsilon=1.0, seed=123)

    observations = [0.0] * 4

    first_actions = [
        first.choose_action(observations)
        for _ in range(10)
    ]

    second_actions = [
        second.choose_action(observations)
        for _ in range(10)
    ]

    assert first_actions == second_actions


def set_dqn_test_q_values(network, action_values):
    """Set predictable Q-values independent of the observation."""
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()

        network.network[-1].bias.copy_(
            torch.tensor(action_values, dtype=torch.float32)
        )


def test_standard_dqn_remains_the_default():
    algorithm = make_dqn()

    assert algorithm.double_dqn is False


def test_double_dqn_uses_online_selection_and_target_evaluation():
    algorithm = make_dqn(
        double_dqn=True,
        batch_size=1,
        discount_factor=0.9,
        target_update_interval=100,
    )

    set_dqn_test_q_values(algorithm.online_network, [10.0, 0.0])
    set_dqn_test_q_values(algorithm.target_network, [2.0, 8.0])

    algorithm.remember(
        [0.0] * 4,
        0,
        1.0,
        [1.0] * 4,
    )

    metrics = algorithm.train_step()

    # Online chooses action 0; target evaluates action 0 as 2.
    assert metrics["mean_target"] == pytest.approx(2.8)


def test_standard_dqn_still_uses_target_network_maximum():
    algorithm = make_dqn(
        double_dqn=False,
        batch_size=1,
        discount_factor=0.9,
        target_update_interval=100,
    )

    set_dqn_test_q_values(algorithm.online_network, [10.0, 0.0])
    set_dqn_test_q_values(algorithm.target_network, [2.0, 8.0])

    algorithm.remember(
        [0.0] * 4,
        0,
        1.0,
        [1.0] * 4,
    )

    metrics = algorithm.train_step()

    # Standard DQN takes the maximum target-network value: 8.
    assert metrics["mean_target"] == pytest.approx(8.2)


def test_double_dqn_does_not_bootstrap_terminal_transitions():
    algorithm = make_dqn(
        double_dqn=True,
        batch_size=1,
        discount_factor=0.9,
        target_update_interval=100,
    )

    set_dqn_test_q_values(algorithm.online_network, [10.0, 0.0])
    set_dqn_test_q_values(algorithm.target_network, [2.0, 8.0])

    algorithm.remember(
        [0.0] * 4,
        0,
        1.0,
        [1.0] * 4,
        terminated=True,
    )

    metrics = algorithm.train_step()

    assert metrics["mean_target"] == pytest.approx(1.0)


def test_double_dqn_bootstraps_truncated_transitions():
    algorithm = make_dqn(
        double_dqn=True,
        batch_size=1,
        discount_factor=0.9,
        target_update_interval=100,
    )

    set_dqn_test_q_values(algorithm.online_network, [10.0, 0.0])
    set_dqn_test_q_values(algorithm.target_network, [2.0, 8.0])

    algorithm.remember(
        [0.0] * 4,
        0,
        1.0,
        [1.0] * 4,
        terminated=False,
        truncated=True,
    )

    metrics = algorithm.train_step()

    assert metrics["mean_target"] == pytest.approx(2.8)


def test_dqn_rejects_non_boolean_double_dqn_option():
    with pytest.raises(TypeError):
        DQN(double_dqn=1)



def test_dqn_dueling_is_disabled_by_default():
    algorithm = make_dqn()

    assert algorithm.dueling is False
    assert algorithm.online_network.dueling is False
    assert algorithm.target_network.dueling is False


def test_dqn_can_configure_dueling_networks():
    algorithm = make_dqn(dueling=True)

    assert algorithm.dueling is True
    assert algorithm.online_network.dueling is True
    assert algorithm.target_network.dueling is True


def test_dqn_dueling_online_and_target_networks_start_identical():
    algorithm = make_dqn(dueling=True)

    for online, target in zip(
        algorithm.online_network.parameters(),
        algorithm.target_network.parameters(),
    ):
        assert torch.equal(online, target)


def test_dqn_dueling_target_network_parameters_are_frozen():
    algorithm = make_dqn(dueling=True)

    assert all(
        not parameter.requires_grad
        for parameter in algorithm.target_network.parameters()
    )


def test_dqn_rejects_non_boolean_dueling_option():
    with pytest.raises(TypeError):
        DQN(dueling=1)


def test_double_dueling_dqn_trains_successfully():
    algorithm = make_dqn(
        double_dqn=True,
        dueling=True,
        batch_size=2,
    )

    for index in range(2):
        algorithm.remember(
            [float(index)] * 4,
            index % 2,
            1.0,
            [float(index + 1)] * 4,
        )

    metrics = algorithm.train_step()

    assert metrics is not None
    assert metrics["loss"] >= 0.0
    assert metrics["updates"] == 1.0

    gradients = [
        parameter.grad
        for parameter in algorithm.online_network.parameters()
        if parameter.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

def test_dqn_uses_uniform_replay_by_default():
    algorithm = make_dqn()

    assert algorithm.prioritized_replay is False
    assert isinstance(algorithm.replay_buffer, ExperienceReplayBuffer)


def test_dqn_can_enable_prioritized_replay():
    algorithm = make_dqn(
        prioritized_replay=True,
        priority_alpha=0.7,
        priority_beta=0.5,
        priority_epsilon=1e-5,
    )

    assert algorithm.prioritized_replay is True
    assert isinstance(
        algorithm.replay_buffer,
        PrioritizedExperienceReplayBuffer,
    )
    assert algorithm.replay_buffer.alpha == pytest.approx(0.7)
    assert algorithm.replay_buffer.beta == pytest.approx(0.5)
    assert algorithm.replay_buffer.priority_epsilon == pytest.approx(1e-5)


def test_dqn_rejects_non_boolean_prioritized_replay():
    with pytest.raises(TypeError):
        DQN(prioritized_replay=1)


@pytest.mark.parametrize("option", ["priority_alpha", "priority_beta"])
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_dqn_rejects_invalid_priority_probability(option, value):
    with pytest.raises(ValueError):
        DQN(**{option: value})


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_dqn_rejects_invalid_priority_epsilon(value):
    with pytest.raises(ValueError):
        DQN(priority_epsilon=value)


def test_prioritized_dqn_stores_transitions():
    algorithm = make_dqn(prioritized_replay=True)

    algorithm.remember(
        [0.0] * 4,
        0,
        1.0,
        [1.0] * 4,
    )

    assert len(algorithm.replay_buffer) == 1
    assert algorithm.replay_buffer.total_priority > 0.0


def test_prioritized_dqn_trains_with_importance_weights():
    algorithm = make_dqn(
        prioritized_replay=True,
        batch_size=2,
    )

    for index in range(2):
        algorithm.remember(
            [float(index)] * 4,
            index % 2,
            float(index + 1),
            [float(index + 1)] * 4,
        )

    metrics = algorithm.train_step()

    assert metrics is not None
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["updates"] == 1.0


def test_prioritized_dqn_updates_priorities_from_td_errors(monkeypatch):
    algorithm = make_dqn(
        prioritized_replay=True,
        batch_size=2,
    )

    for index in range(2):
        algorithm.remember(
            [float(index)] * 4,
            index % 2,
            float(index + 1),
            [float(index + 1)] * 4,
        )

    original_update = algorithm.replay_buffer.update_priorities
    captured = {}

    def capture_update(indices, priorities):
        captured["indices"] = list(indices)
        captured["priorities"] = list(priorities)
        original_update(indices, priorities)

    monkeypatch.setattr(
        algorithm.replay_buffer,
        "update_priorities",
        capture_update,
    )

    metrics = algorithm.train_step()

    assert metrics is not None
    assert len(captured["indices"]) == 2
    assert len(captured["priorities"]) == 2
    assert all(
        isinstance(priority, float)
        and torch.isfinite(torch.tensor(priority)).item()
        and priority >= 0.0
        for priority in captured["priorities"]
    )


def test_prioritized_double_dueling_dqn_trains_successfully():
    algorithm = make_dqn(
        prioritized_replay=True,
        double_dqn=True,
        dueling=True,
        batch_size=2,
    )

    for index in range(2):
        algorithm.remember(
            [float(index)] * 4,
            index % 2,
            1.0,
            [float(index + 1)] * 4,
        )

    metrics = algorithm.train_step()

    assert metrics is not None
    assert metrics["loss"] >= 0.0
    assert metrics["updates"] == 1.0
    assert algorithm.online_network.dueling is True
    assert algorithm.target_network.dueling is True


def test_deterministic_selection_ignores_epsilon():
    algorithm = make_dqn(epsilon=1.0)
    set_dqn_test_q_values(algorithm.online_network, [1.0, 5.0])

    for _ in range(10):
        assert algorithm.choose_action(
            [0.0] * 4, deterministic=True
        ) == 1

    assert algorithm.epsilon == 1.0



def test_dqn_deterministic_selection_preserves_training_mode():
    algorithm = make_dqn(epsilon=1.0)
    algorithm.online_network.train()

    algorithm.choose_action([0.0] * 4, deterministic=True)

    assert algorithm.online_network.training is True



def test_dqn_deterministic_selection_preserves_evaluation_mode():
    algorithm = make_dqn(epsilon=1.0)
    algorithm.online_network.eval()

    algorithm.choose_action([0.0] * 4, deterministic=True)

    assert algorithm.online_network.training is False

@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_dqn_deterministic_selection_rejects_non_boolean_values(value):
    algorithm = make_dqn()

    with pytest.raises(TypeError):
        algorithm.choose_action([0.0] * 4, deterministic=value)
