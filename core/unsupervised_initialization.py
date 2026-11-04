from core.unsupervised_registry import (
    UnsupervisedLearningRegistry,
    unsupervised_learning_registry,
)
from core.learning.clustering import KMeansClustering
from core.learning.autoencoder import Autoencoder
from core.learning.representation import RepresentationLearner
from core.learning.anomaly_detection import ReconstructionAnomalyDetector
from core.learning.vae import VariationalAutoencoder
from core.learning.gan import GenerativeAdversarialNetwork


BUILTIN_UNSUPERVISED_COMPONENTS = (
    ("kmeans", KMeansClustering),
    ("autoencoder", Autoencoder),
    ("representation", RepresentationLearner),
    ("anomaly_detection", ReconstructionAnomalyDetector),
    ("vae", VariationalAutoencoder),
    ("gan", GenerativeAdversarialNetwork),
)


def initialize_builtin_unsupervised_components(
    registry: UnsupervisedLearningRegistry = unsupervised_learning_registry,
) -> UnsupervisedLearningRegistry:
    """Register Agron's built-in unsupervised learning components."""

    for name, component in BUILTIN_UNSUPERVISED_COMPONENTS:
        if not registry.is_registered(name):
            registry.register(name, component)

    return registry
