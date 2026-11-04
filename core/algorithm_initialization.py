from core.algorithm_registry import AlgorithmRegistry, algorithm_registry
from core.algorithm_selector import AlgorithmMetadata, AlgorithmSelector

from core.algorithms.optimizers.adamw import AdamWAlgorithm
from core.algorithms.optimizers.sgd import SGDAlgorithm
from core.algorithms.optimizers.rmsprop import RMSpropAlgorithm


BUILTIN_OPTIMIZERS = (
    AdamWAlgorithm,
    SGDAlgorithm,
    RMSpropAlgorithm,
)

OPTIMIZER_METADATA = (
    AlgorithmMetadata(
        name="adamw",
        category="optimizer",
        supported_architectures=("transformer", "rnn", "lstm", "gru"),
        priority=10,
        description="Adaptive Adam optimizer with decoupled weight decay.",
    ),
    AlgorithmMetadata(
        name="sgd",
        category="optimizer",
        supported_architectures=("transformer", "rnn", "lstm", "gru"),
        priority=20,
        description="Stochastic gradient descent with optional momentum.",
    ),
    AlgorithmMetadata(
        name="rmsprop",
        category="optimizer",
        supported_architectures=("transformer", "rnn", "lstm", "gru"),
        priority=30,
        description="Adaptive optimizer using a moving average of squared gradients.",
    ),
)


def initialize_builtin_algorithms(
    registry: AlgorithmRegistry = algorithm_registry,
    selector: AlgorithmSelector | None = None,
) -> AlgorithmSelector:
    """Register built-in optimizers and their selection metadata."""

    if selector is None:
        selector = AlgorithmSelector(registry)

    if selector.registry is not registry:
        raise ValueError("Selector must use the supplied algorithm registry.")

    for algorithm in BUILTIN_OPTIMIZERS:
        name = algorithm.algorithm_name

        if not registry.is_registered(name):
            registry.register(name, algorithm)

    existing_metadata = set(selector.list_metadata())

    for metadata in OPTIMIZER_METADATA:
        if metadata.name not in existing_metadata:
            selector.register_metadata(metadata)

    return selector
