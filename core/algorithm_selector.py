from dataclasses import dataclass, field
from typing import Any, Optional

from core.algorithm_registry import AlgorithmRegistry, algorithm_registry


@dataclass(frozen=True)
class AlgorithmMetadata:
    """Describes an algorithm's supported capabilities and requirements."""

    name: str
    category: str
    tasks: tuple[str, ...] = ()
    supported_architectures: tuple[str, ...] = ()
    required_device: str = "any"
    min_memory_gb: float = 0.0
    priority: int = 100
    description: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Algorithm metadata name cannot be empty.")

        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("Algorithm category cannot be empty.")

        if self.required_device not in {"any", "cpu", "cuda"}:
            raise ValueError(
                "required_device must be 'any', 'cpu', or 'cuda'."
            )

        if (
            isinstance(self.min_memory_gb, bool)
            or not isinstance(self.min_memory_gb, (int, float))
            or self.min_memory_gb < 0
        ):
            raise ValueError("min_memory_gb must be a non-negative number.")

        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("priority must be an integer.")


@dataclass(frozen=True)
class AlgorithmSelection:
    """Explains the outcome of an algorithm selection."""

    selected_name: Optional[str]
    reason: str
    candidates_considered: tuple[str, ...] = field(default_factory=tuple)


class AlgorithmSelector:
    """Selects registered algorithms using compatibility and priority."""

    def __init__(
        self,
        registry: AlgorithmRegistry = algorithm_registry,
    ):
        self.registry = registry
        self._metadata: dict[str, AlgorithmMetadata] = {}

    def register_metadata(self, metadata: AlgorithmMetadata) -> None:
        """Register metadata for an algorithm already in the registry."""

        if not isinstance(metadata, AlgorithmMetadata):
            raise TypeError("metadata must be AlgorithmMetadata.")

        name = metadata.name.strip().lower()

        if not self.registry.is_registered(name):
            raise KeyError(
                f"Algorithm '{name}' must be registered before its metadata."
            )

        if name in self._metadata:
            raise ValueError(
                f"Metadata for algorithm '{name}' already exists."
            )

        normalized = AlgorithmMetadata(
            name=name,
            category=metadata.category.strip().lower(),
            tasks=tuple(task.strip().lower() for task in metadata.tasks),
            supported_architectures=tuple(
                architecture.strip().lower()
                for architecture in metadata.supported_architectures
            ),
            required_device=metadata.required_device,
            min_memory_gb=metadata.min_memory_gb,
            priority=metadata.priority,
            description=metadata.description,
        )

        self._metadata[name] = normalized

    def list_metadata(self) -> list[str]:
        """Return algorithm names with registered metadata."""
        return sorted(self._metadata)

    def select(
        self,
        task: str,
        category: str,
        architecture: Optional[str] = None,
        device: str = "cpu",
        available_memory_gb: Optional[float] = None,
    ) -> AlgorithmSelection:
        """Select the highest-priority compatible registered algorithm."""

        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string.")

        if not isinstance(category, str) or not category.strip():
            raise ValueError("category must be a non-empty string.")

        if not isinstance(device, str) or device.strip().lower() not in {
            "cpu", "cuda"
        }:
            raise ValueError("device must be 'cpu' or 'cuda'.")

        if architecture is not None:
            if not isinstance(architecture, str) or not architecture.strip():
                raise ValueError("architecture must be a non-empty string.")

        if available_memory_gb is not None:
            if (
                isinstance(available_memory_gb, bool)
                or not isinstance(available_memory_gb, (int, float))
                or available_memory_gb < 0
            ):
                raise ValueError(
                    "available_memory_gb must be a non-negative number."
                )

        task = task.strip().lower()
        category = category.strip().lower()
        device = device.strip().lower()
        architecture = (
            architecture.strip().lower()
            if architecture is not None else None
        )

        candidates = []
        rejected = []

        for name in self.registry.list_algorithms():
            metadata = self._metadata.get(name)

            if metadata is None:
                continue

            if metadata.category != category:
                continue

            if metadata.tasks and task not in metadata.tasks:
                continue

            if (
                metadata.supported_architectures
                and architecture not in metadata.supported_architectures
            ):
                rejected.append(f"{name}: incompatible architecture")
                continue

            if (
                metadata.required_device != "any"
                and metadata.required_device != device
            ):
                rejected.append(f"{name}: incompatible device")
                continue

            if (
                available_memory_gb is not None
                and metadata.min_memory_gb > available_memory_gb
            ):
                rejected.append(f"{name}: insufficient available memory")
                continue

            candidates.append(metadata)

        if not candidates:
            reason = (
                f"No registered algorithm matches task '{task}' "
                f"and category '{category}'."
            )

            if rejected:
                reason += " Rejections: " + "; ".join(rejected)

            return AlgorithmSelection(
                selected_name=None,
                reason=reason,
                candidates_considered=tuple(rejected),
            )

        candidates.sort(key=lambda item: (item.priority, item.name))
        selected = candidates[0]

        return AlgorithmSelection(
            selected_name=selected.name,
            reason=(
                f"Selected '{selected.name}' because it matches the "
                f"requested task and category, passes compatibility "
                f"checks, and has priority {selected.priority}."
            ),
            candidates_considered=tuple(
                item.name for item in candidates
            ),
        )

    def build_selected(
        self,
        selection: AlgorithmSelection,
        model: Any,
        config: Any,
    ) -> Any:
        """Build the selected algorithm component."""

        if not isinstance(selection, AlgorithmSelection):
            raise TypeError("selection must be AlgorithmSelection.")

        if selection.selected_name is None:
            raise RuntimeError(selection.reason)

        return self.registry.build_algorithm(
            selection.selected_name,
            model,
            config,
        )
