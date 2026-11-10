"""Self-supervised contrastive learning trainer."""

import torch
from torch import nn

from core.interfaces import LearningAlgorithmInterface


class ContrastiveLearning(LearningAlgorithmInterface):
    """Train a representation model using paired augmented views."""

    learning_algorithm_name = "contrastive_learning"

    def train_step(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        """Perform one NT-Xent contrastive learning update."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer.")

        if not isinstance(batch, dict):
            raise TypeError("batch must be a dictionary.")

        required_keys = {"first_view", "second_view"}

        if not required_keys.issubset(batch):
            raise ValueError(
                "Batch must contain 'first_view' and 'second_view'."
            )

        first_view = batch["first_view"]
        second_view = batch["second_view"]

        for name, view in (
            ("first_view", first_view),
            ("second_view", second_view),
        ):
            if not isinstance(view, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor.")

            if not view.is_floating_point() or view.is_complex():
                raise TypeError(
                    f"{name} must have a real floating-point dtype."
                )

            if view.ndim != 2:
                raise ValueError(
                    f"{name} must have shape [batch_size, input_dim]."
                )

            if view.shape[0] == 0 or view.shape[1] == 0:
                raise ValueError(f"{name} cannot have an empty dimension.")

            if not torch.isfinite(view).all().item():
                raise ValueError(f"{name} must contain finite values.")

        if first_view.shape != second_view.shape:
            raise ValueError(
                "Both views must have identical batch and feature dimensions."
            )

        if first_view.device != second_view.device:
            raise ValueError("Both views must be on the same device.")

        if first_view.dtype != second_view.dtype:
            raise ValueError("Both views must have the same dtype.")

        if first_view.shape[0] < 2:
            raise ValueError(
                "Contrastive learning requires at least two paired examples."
            )

        try:
            model_parameters = list(model.parameters())
        except Exception as error:
            raise ValueError("Could not inspect model parameters.") from error

        if not model_parameters:
            raise ValueError("Model must contain trainable parameters.")

        model_device = model_parameters[0].device

        if any(parameter.device != model_device for parameter in model_parameters):
            raise ValueError("All model parameters must be on the same device.")

        if first_view.device != model_device:
            raise ValueError("Both views must be on the same device as the model.")

        trainable_parameters = {
            id(parameter)
            for parameter in model_parameters
            if parameter.requires_grad
        }

        optimizer_parameters = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

        if not trainable_parameters:
            raise ValueError("Model must contain trainable parameters.")

        if not trainable_parameters.intersection(optimizer_parameters):
            raise ValueError(
                "Optimizer must contain at least one trainable model parameter."
            )

        if not callable(getattr(model, "contrastive_loss", None)):
            raise TypeError(
                "Model must implement a callable contrastive_loss method."
            )

        previous_training_mode = model.training
        model.train()

        try:
            loss = model.contrastive_loss(first_view, second_view)

            if not isinstance(loss, torch.Tensor):
                raise TypeError(
                    "contrastive_loss must return a PyTorch tensor."
                )

            if loss.ndim != 0:
                raise ValueError("Contrastive loss must be a scalar tensor.")

            if not loss.is_floating_point():
                raise TypeError("Contrastive loss must have a floating-point dtype.")

            if not torch.isfinite(loss).item():
                raise ValueError("Contrastive loss must be finite.")

            if not loss.requires_grad:
                raise ValueError(
                    "Contrastive loss must support gradient computation."
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if not any(
                parameter.grad is not None
                for parameter in model.parameters()
                if parameter.requires_grad
            ):
                raise RuntimeError(
                    "Contrastive loss produced no gradients for model parameters."
                )

            optimizer.step()

            return {
                "loss": float(loss.detach().item()),
                "samples": float(first_view.shape[0]),
            }
        finally:
            model.train(previous_training_mode)
