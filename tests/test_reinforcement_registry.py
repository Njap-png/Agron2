import pytest

from core.learning_registry import LearningAlgorithmRegistry
from core.learning_initialization import (
    initialize_builtin_learning_algorithms,
)
from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement import (
    QLearning, SARSA, DQN, PPO, REINFORCE, A2C, DDPG, TD3, SAC,
)


@pytest.fixture
def registry():
    return initialize_builtin_learning_algorithms(
        LearningAlgorithmRegistry()
    )


def test_q_learning_inherits_base_learning_interface():
    assert issubclass(QLearning, BaseLearningAlgorithmInterface)


def test_sarsa_inherits_base_learning_interface():
    assert issubclass(SARSA, BaseLearningAlgorithmInterface)


def test_dqn_inherits_base_learning_interface():
    assert issubclass(DQN, BaseLearningAlgorithmInterface)


def test_ppo_inherits_base_learning_interface():
    assert issubclass(PPO, BaseLearningAlgorithmInterface)


def test_reinforce_inherits_base_learning_interface():
    assert issubclass(REINFORCE, BaseLearningAlgorithmInterface)


def test_a2c_inherits_base_learning_interface():
    assert issubclass(A2C, BaseLearningAlgorithmInterface)


def test_ddpg_inherits_base_learning_interface():
    assert issubclass(DDPG, BaseLearningAlgorithmInterface)


def test_td3_inherits_base_learning_interface():
    assert issubclass(TD3, BaseLearningAlgorithmInterface)


def test_sac_inherits_base_learning_interface():
    assert issubclass(SAC, BaseLearningAlgorithmInterface)


def test_q_learning_is_registered(registry):
    assert registry.is_registered("q_learning")


def test_sarsa_is_registered(registry):
    assert registry.is_registered("sarsa")


def test_dqn_is_registered(registry):
    assert registry.is_registered("dqn")


def test_ppo_is_registered(registry):
    assert registry.is_registered("ppo")


def test_reinforce_is_registered(registry):
    assert registry.is_registered("reinforce")


def test_a2c_is_registered(registry):
    assert registry.is_registered("a2c")


def test_ddpg_is_registered(registry):
    assert registry.is_registered("ddpg")


def test_td3_is_registered(registry):
    assert registry.is_registered("td3")


def test_sac_is_registered(registry):
    assert registry.is_registered("sac")


def test_registry_builds_q_learning(registry):
    algorithm = registry.build_algorithm("q_learning")

    assert isinstance(algorithm, QLearning)


def test_registry_builds_sarsa(registry):
    algorithm = registry.build_algorithm("sarsa")

    assert isinstance(algorithm, SARSA)


def test_registry_builds_dqn(registry):
    algorithm = registry.build_algorithm("dqn")

    assert isinstance(algorithm, DQN)
    assert not algorithm.is_configured


def test_registry_builds_ppo(registry):
    algorithm = registry.build_algorithm("ppo")

    assert isinstance(algorithm, PPO)
    assert not algorithm.is_configured


def test_registry_builds_reinforce(registry):
    algorithm = registry.build_algorithm("reinforce")

    assert isinstance(algorithm, REINFORCE)
    assert not algorithm.is_configured


def test_registry_builds_a2c(registry):
    algorithm = registry.build_algorithm("a2c")

    assert isinstance(algorithm, A2C)
    assert not algorithm.is_configured


def test_registry_builds_ddpg(registry):
    algorithm = registry.build_algorithm("ddpg")

    assert isinstance(algorithm, DDPG)
    assert not algorithm.is_configured


def test_registry_builds_td3(registry):
    algorithm = registry.build_algorithm("td3")

    assert isinstance(algorithm, TD3)
    assert not algorithm.is_configured


def test_registry_builds_sac(registry):
    algorithm = registry.build_algorithm("sac")

    assert isinstance(algorithm, SAC)
    assert not algorithm.is_configured


def test_registry_lists_all_builtin_algorithms(registry):
    assert registry.list_algorithms() == ['a2c', 'behavior_cloning', 'contrastive_learning', 'ddpg', 'dqn', 'ppo', 'q_learning', 'reinforce', 'sac', 'sarsa', 'self_supervised', 'supervised', 'td3']


def test_registry_initialization_remains_idempotent():
    registry = LearningAlgorithmRegistry()

    initialize_builtin_learning_algorithms(registry)
    initialize_builtin_learning_algorithms(registry)

    assert registry.list_algorithms() == ['a2c', 'behavior_cloning', 'contrastive_learning', 'ddpg', 'dqn', 'ppo', 'q_learning', 'reinforce', 'sac', 'sarsa', 'self_supervised', 'supervised', 'td3']


def test_registry_does_not_run_rl_as_neural_training(registry):
    import torch

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    with pytest.raises(TypeError):
        registry.run_step(
            "q_learning",
            model,
            {},
            optimizer,
        )

    with pytest.raises(TypeError):
        registry.run_step(
            "ppo",
            model,
            {},
            optimizer,
        )

    with pytest.raises(TypeError):
        registry.run_step(
            "reinforce",
            model,
            {},
            optimizer,
        )


def test_registry_preserves_supervised_training(registry):
    from core.interfaces import LearningAlgorithmInterface

    algorithm = registry.build_algorithm("supervised")

    assert isinstance(algorithm, LearningAlgorithmInterface)
