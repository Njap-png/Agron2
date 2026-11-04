from typing import Callable, Any


UnsupervisedLearningBuilder = Callable[..., Any]


class UnsupervisedLearningRegistry:
    """Registry for Agron's unsupervised learning components."""

    def __init__(self):
        self._components: dict[str, type] = {}

    def register(self, name: str, builder: type) -> None:
        if not isinstance(name, str):
            raise TypeError("Component name must be a string.")

        name = name.strip().lower()

        if not name:
            raise ValueError("Component name cannot be empty.")

        if not isinstance(builder, type):
            raise TypeError("Builder must be a component class.")

        if name in self._components:
            raise ValueError(
                f"Component '{name}' is already registered."
            )

        self._components[name] = builder

    def get_builder(self, name: str) -> type:
        """Return a registered component class without constructing it."""
        if not isinstance(name, str):
            raise TypeError("Component name must be a string.")

        name = name.strip().lower()

        if name not in self._components:
            available = ", ".join(self.list_components()) or "None"
            raise KeyError(
                f"Component '{name}' not found. "
                f"Available components: {available}"
            )

        return self._components[name]

    def get(self, name: str, **kwargs: Any) -> Any:
        """Construct a registered component with optional arguments."""
        builder = self.get_builder(name)
        return builder(**kwargs)

    def list_components(self) -> list[str]:
        return sorted(self._components.keys())

    def is_registered(self, name: str) -> bool:
        if not isinstance(name, str):
            return False

        return name.strip().lower() in self._components

    def unregister(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError("Component name must be a string.")

        name = name.strip().lower()

        if name not in self._components:
            raise KeyError(
                f"Component '{name}' is not registered."
            )

        del self._components[name]


unsupervised_learning_registry = UnsupervisedLearningRegistry()
