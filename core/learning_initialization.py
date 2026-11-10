from core.learning_registry import (
    LearningAlgorithmRegistry,
    learning_algorithm_registry,
)
from core.learning.supervised import SupervisedLearning
from core.learning.imitation.behavior_cloning import BehaviorCloning
from core.learning.contrastive.trainer import ContrastiveLearning
from core.learning.self_supervised import SelfSupervisedLearning
from core.learning.reinforcement.q_learning import QLearning
from core.learning.reinforcement.sarsa import SARSA
from core.learning.reinforcement.dqn import DQN
from core.learning.reinforcement.ppo import PPO
from core.learning.reinforcement.reinforce import REINFORCE
from core.learning.reinforcement.a2c import A2C
from core.learning.reinforcement.ddpg import DDPG
from core.learning.reinforcement.td3 import TD3
from core.learning.reinforcement.sac import SAC


BUILTIN_LEARNING_ALGORITHMS = (
    BehaviorCloning,
    ContrastiveLearning,
    SupervisedLearning,
    SelfSupervisedLearning,
    QLearning,
    SARSA,
    DQN,
    PPO,
    REINFORCE,
    A2C,
    DDPG,
    TD3,
    SAC,
)


def initialize_builtin_learning_algorithms(
    registry: LearningAlgorithmRegistry = learning_algorithm_registry,
) -> LearningAlgorithmRegistry:
    """Register Agron's built-in learning algorithms."""

    for algorithm in BUILTIN_LEARNING_ALGORITHMS:
        name = algorithm.learning_algorithm_name

        if not registry.is_registered(name):
            registry.register(name, algorithm)

    return registry
