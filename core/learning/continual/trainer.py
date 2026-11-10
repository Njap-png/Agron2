"""Training support for Elastic Weight Consolidation."""

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import nn

from core.learning.continual.ewc import ElasticWeightConsolidation


class ContinualLearningTrainer:
    """Combine a task loss with an Elastic Weight Consolidation penalty."""

    def train_step(
        self,
        model: nn.Module,
        batch: Mapping[str, Any],
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[nn.Module, Mapping[str, Any]], torch.Tensor],
        ewc: ElasticWeightConsolidation,
    ) -> dict[str, float]:
        """Perform one training step while protecting consolidated knowledge."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer.")

        if not isinstance(batch, Mapping):
            raise TypeError("batch must be a mapping.")

        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable.")

        if not isinstance(ewc, ElasticWeightConsolidation):
            raise TypeError(
                "ewc must be an ElasticWeightConsolidation instance."
            )

        trainable_parameters = {
            id(parameter)
            for parameter in model.parameters()
            if parameter.requires_grad
        }

        if not trainable_parameters:
            raise ValueError("model must contain trainable parameters.")

        optimizer_parameters = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

        if not trainable_parameters.intersection(optimizer_parameters):
            raise ValueError(
                "optimizer must contain at least one trainable model parameter."
            )

        if not batch:
            raise ValueError("batch cannot be empty.")

        batch_size = None
        for value in batch.values():
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                if value.shape[0] == 0:
                    raise ValueError("Batch tensors cannot have an empty batch.")
                batch_size = int(value.shape[0])
                break

        if batch_size is None:
            raise ValueError("batch must contain a non-empty tensor.")

        parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ]

        devices = {parameter.device for parameter in parameters}
        if len(devices) != 1:
            raise ValueError("Trainable model parameters must share one device.")

        model_device = next(iter(devices))

        for key, value in batch.items():
            if isinstance(value, torch.Tensor) and value.device != model_device:
                raise ValueError(
                    f"Batch tensor '{key}' must be on the model device."
                )

        previous_training_mode = model.training
        model.train()

        try:
            task_loss = loss_fn(model, batch)

            if not isinstance(task_loss, torch.Tensor):
                raise TypeError("loss_fn must return a PyTorch tensor.")

            if task_loss.ndim != 0:
                raise ValueError("Task loss must be a scalar tensor.")

            if not task_loss.is_floating_point():
                raise TypeError("Task loss must have a floating-point dtype.")

            if not torch.isfinite(task_loss).item():
                raise FloatingPointError("Task loss must be finite.")

            if not task_loss.requires_grad:
                raise ValueError("Task loss must support gradient computation.")

            ewc_penalty = ewc.penalty(model)

            if not isinstance(ewc_penalty, torch.Tensor):
                raise TypeError("EWC penalty must be a PyTorch tensor.")

            if ewc_penalty.ndim != 0 or not ewc_penalty.is_floating_point():
                raise ValueError("EWC penalty must be a scalar floating-point tensor.")

            if not torch.isfinite(ewc_penalty).item():
                raise FloatingPointError("EWC penalty must be finite.")

            total_loss = task_loss + ewc_penalty

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            return {
                "task_loss": float(task_loss.detach().item()),
                "ewc_penalty": float(ewc_penalty.detach().item()),
                "total_loss": float(total_loss.detach().item()),
                "samples": float(batch_size),
            }
        finally:
            model.train(previous_training_mode)
