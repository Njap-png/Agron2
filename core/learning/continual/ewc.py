"""Elastic Weight Consolidation for continual learning."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
from torch import nn


class ElasticWeightConsolidation:
    """Diagonal Fisher-based regularization for continual learning."""

    def __init__(self, strength: float = 1000.0, gamma: float = 1.0):
        for name, value in (("strength", strength), ("gamma", gamma)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number.")
            if not torch.isfinite(torch.tensor(float(value))).item():
                raise ValueError(f"{name} must be finite.")

        if strength < 0:
            raise ValueError("strength cannot be negative.")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in the range [0, 1].")

        self.strength = float(strength)
        self.gamma = float(gamma)
        self.num_tasks = 0
        self._fisher: dict[str, torch.Tensor] = {}
        self._parameters: dict[str, torch.Tensor] = {}
        self._shapes: dict[str, tuple[int, ...]] = {}

    @staticmethod
    def _get_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        parameters = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        if not parameters:
            raise ValueError("model must contain trainable parameters.")

        devices = {parameter.device for parameter in parameters.values()}
        if len(devices) != 1:
            raise ValueError("Trainable parameters must share one device.")

        for name, parameter in parameters.items():
            if not parameter.is_floating_point():
                raise TypeError(f"Parameter '{name}' must be floating-point.")
            if not torch.isfinite(parameter).all().item():
                raise ValueError(f"Parameter '{name}' contains non-finite values.")

        return parameters

    def estimate_fisher(
        self,
        model: nn.Module,
        batches: Iterable[Mapping[str, Any]],
        loss_fn: Callable[[nn.Module, Mapping[str, Any]], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Estimate diagonal empirical Fisher using scalar batch-mean losses.

        Squared batch gradients are weighted by batch size. This is a
        minibatch approximation, not an exact per-example Fisher estimate.
        """
        parameters = self._get_parameters(model)

        if isinstance(batches, (str, bytes, Mapping)):
            raise TypeError("batches must be an iterable of batch mappings.")
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable.")

        fisher = {
            name: torch.zeros_like(parameter, device="cpu")
            for name, parameter in parameters.items()
        }

        total_samples = 0
        was_training = model.training
        model.eval()

        try:
            for batch in batches:
                if not isinstance(batch, Mapping):
                    raise TypeError("Every batch must be a mapping.")

                batch_size = None
                for value in batch.values():
                    if isinstance(value, torch.Tensor) and value.ndim > 0:
                        if value.shape[0] == 0:
                            raise ValueError("Batch tensors cannot be empty.")
                        batch_size = int(value.shape[0])
                        break

                if batch_size is None:
                    raise ValueError("Each batch needs a non-empty tensor.")

                loss = loss_fn(model, batch)
                if not isinstance(loss, torch.Tensor):
                    raise TypeError("loss_fn must return a tensor.")
                if loss.ndim != 0 or not loss.is_floating_point():
                    raise ValueError("loss_fn must return a scalar floating-point loss.")
                if not torch.isfinite(loss).item():
                    raise ValueError("Loss must be finite.")
                if not loss.requires_grad:
                    raise ValueError("Loss must support gradient computation.")

                gradients = torch.autograd.grad(
                    loss,
                    tuple(parameters.values()),
                    allow_unused=True,
                )

                for (name, _), gradient in zip(parameters.items(), gradients):
                    if gradient is None:
                        continue
                    if not torch.isfinite(gradient).all().item():
                        raise ValueError(f"Non-finite gradient for '{name}'.")
                    fisher[name].add_(
                        gradient.detach().cpu().square(),
                        alpha=batch_size,
                    )

                total_samples += batch_size

            if total_samples == 0:
                raise ValueError("Cannot estimate Fisher from an empty dataset.")

            return {
                name: value.div(total_samples).clone()
                for name, value in fisher.items()
            }
        finally:
            model.train(was_training)

    def consolidate(
        self,
        model: nn.Module,
        fisher: Mapping[str, torch.Tensor],
    ) -> None:
        """Store the current task's parameter reference and Fisher importance."""
        parameters = self._get_parameters(model)

        if not isinstance(fisher, Mapping):
            raise TypeError("fisher must be a mapping.")
        if set(fisher) != set(parameters):
            raise ValueError("Fisher names must match trainable model parameters.")

        validated = {}
        for name, parameter in parameters.items():
            importance = fisher[name]

            if not isinstance(importance, torch.Tensor):
                raise TypeError(f"Fisher entry '{name}' must be a tensor.")
            if importance.shape != parameter.shape:
                raise ValueError(f"Fisher shape mismatch for '{name}'.")
            if not importance.is_floating_point():
                raise TypeError(f"Fisher entry '{name}' must be floating-point.")
            if not torch.isfinite(importance).all().item():
                raise ValueError(f"Fisher entry '{name}' must be finite.")
            if (importance < 0).any().item():
                raise ValueError(f"Fisher entry '{name}' cannot be negative.")

            validated[name] = importance.detach().cpu().to(
                dtype=parameter.dtype
            ).clone()

        new_fisher = {}
        for name, importance in validated.items():
            if self.num_tasks:
                new_fisher[name] = self.gamma * self._fisher[name] + importance
            else:
                new_fisher[name] = importance.clone()

        new_parameters = {
            name: parameter.detach().cpu().clone()
            for name, parameter in parameters.items()
        }

        self._fisher = new_fisher
        self._parameters = new_parameters
        self._shapes = {
            name: tuple(parameter.shape)
            for name, parameter in parameters.items()
        }
        self.num_tasks += 1

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """Calculate the EWC penalty for the model's current parameters."""
        parameters = self._get_parameters(model)
        first = next(iter(parameters.values()))

        if not self.num_tasks:
            return first.sum() * 0.0

        if set(parameters) != set(self._parameters):
            raise ValueError("Model parameter names differ from consolidated state.")

        penalty = first.new_zeros(())
        for name, parameter in parameters.items():
            if tuple(parameter.shape) != self._shapes[name]:
                raise ValueError(f"Parameter shape changed for '{name}'.")

            reference = self._parameters[name].to(
                device=parameter.device, dtype=parameter.dtype
            )
            importance = self._fisher[name].to(
                device=parameter.device, dtype=parameter.dtype
            )
            penalty = penalty + (
                importance * (parameter - reference).square()
            ).sum()

        return 0.5 * self.strength * penalty

    def state_dict(self) -> dict[str, Any]:
        """Return a detached copy of the EWC state."""
        return {
            "strength": self.strength,
            "gamma": self.gamma,
            "num_tasks": self.num_tasks,
            "fisher": {name: value.clone() for name, value in self._fisher.items()},
            "parameters": {
                name: value.clone() for name, value in self._parameters.items()
            },
            "shapes": dict(self._shapes),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate the complete state before replacing the current state."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping.")

        expected = {
            "strength", "gamma", "num_tasks",
            "fisher", "parameters", "shapes",
        }
        if set(state) != expected:
            raise ValueError("State has missing or unexpected keys.")

        replacement = ElasticWeightConsolidation(
            strength=state["strength"],
            gamma=state["gamma"],
        )

        tasks = state["num_tasks"]
        if isinstance(tasks, bool) or not isinstance(tasks, int) or tasks < 0:
            raise ValueError("num_tasks must be a non-negative integer.")

        fisher = state["fisher"]
        parameters = state["parameters"]
        shapes = state["shapes"]

        if not all(isinstance(item, Mapping) for item in (fisher, parameters, shapes)):
            raise TypeError("Fisher, parameters, and shapes must be mappings.")
        if set(fisher) != set(parameters) or set(fisher) != set(shapes):
            raise ValueError("State parameter names do not match.")
        if (tasks == 0) != (len(fisher) == 0):
            raise ValueError("Task count and stored parameter state are inconsistent.")

        new_fisher = {}
        new_parameters = {}
        new_shapes = {}

        for name in fisher:
            importance = fisher[name]
            reference = parameters[name]
            shape = shapes[name]

            if not isinstance(name, str) or not name:
                raise ValueError("Parameter names must be non-empty strings.")
            if not isinstance(importance, torch.Tensor):
                raise TypeError(f"Fisher entry '{name}' must be a tensor.")
            if not isinstance(reference, torch.Tensor):
                raise TypeError(f"Parameter snapshot '{name}' must be a tensor.")
            if not isinstance(shape, (tuple, list)):
                raise TypeError(f"Shape for '{name}' must be a tuple or list.")

            normalized_shape = tuple(shape)
            if any(
                isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension < 0
                for dimension in normalized_shape
            ):
                raise ValueError(f"Invalid shape for '{name}'.")
            if tuple(importance.shape) != normalized_shape:
                raise ValueError(f"Fisher shape mismatch for '{name}'.")
            if tuple(reference.shape) != normalized_shape:
                raise ValueError(f"Parameter shape mismatch for '{name}'.")
            if not importance.is_floating_point() or not reference.is_floating_point():
                raise TypeError(f"EWC tensors for '{name}' must be floating-point.")
            if not torch.isfinite(importance).all().item():
                raise ValueError(f"Fisher entry '{name}' must be finite.")
            if not torch.isfinite(reference).all().item():
                raise ValueError(f"Parameter snapshot '{name}' must be finite.")
            if (importance < 0).any().item():
                raise ValueError(f"Fisher entry '{name}' cannot be negative.")

            new_fisher[name] = importance.detach().cpu().clone()
            new_parameters[name] = reference.detach().cpu().clone()
            new_shapes[name] = normalized_shape

        replacement.num_tasks = tasks
        replacement._fisher = new_fisher
        replacement._parameters = new_parameters
        replacement._shapes = new_shapes

        self.__dict__.update(replacement.__dict__)
