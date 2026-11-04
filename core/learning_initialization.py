from core.learning_registry import (
    LearningAlgorithmRegistry,
    learning_algorithm_registry,
)
from core.learning.supervised import SupervisedLearning


BUILTIN_LEARNING_ALGORITHMS = (
    SupervisedLearning,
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
