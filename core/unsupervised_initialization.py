from core.unsupervised_registry import (
    UnsupervisedLearningRegistry,
    unsupervised_learning_registry,
)
from core.learning.clustering import KMeansClustering


BUILTIN_UNSUPERVISED_COMPONENTS = (
    KMeansClustering,
)


def initialize_builtin_unsupervised_components(
    registry: UnsupervisedLearningRegistry = unsupervised_learning_registry,
) -> UnsupervisedLearningRegistry:
    """Register Agron's built-in unsupervised learning components."""

    for component in BUILTIN_UNSUPERVISED_COMPONENTS:
        name = "kmeans" if component is KMeansClustering else None

        if name is None:
            raise ValueError(
                f"No registry name defined for {component.__name__}."
            )

        if not registry.is_registered(name):
            registry.register(name, component)

    return registry
