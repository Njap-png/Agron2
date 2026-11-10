"""Supervised behaviour cloning for discrete-action policies."""

import torch
from torch import nn
from torch.nn import functional as F

from core.interfaces import LearningAlgorithmInterface


class BehaviorCloning(LearningAlgorithmInterface):
    """Train a policy network to reproduce expert discrete actions."""

    learning_algorithm_name = "behavior_cloning"

    def train_step(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        """Perform one supervised update using expert demonstrations."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer.")

        if not isinstance(batch, dict):
            raise TypeError("batch must be a dictionary.")

        if "observations" not in batch or "actions" not in batch:
            raise ValueError(
                "Batch must contain 'observations' and 'actions'."
            )

        observations = batch["observations"]
        actions = batch["actions"]

        if not isinstance(observations, torch.Tensor):
            raise TypeError("observations must be a torch.Tensor.")

        if not isinstance(actions, torch.Tensor):
            raise TypeError("actions must be a torch.Tensor.")

        if not observations.is_floating_point() or observations.is_complex():
            raise TypeError("observations must have a floating-point dtype.")

        if observations.ndim != 2:
            raise ValueError(
                "observations must have shape [batch_size, observation_dim]."
            )

        if observations.shape[0] == 0 or observations.shape[1] == 0:
            raise ValueError("observations cannot have an empty dimension.")

        if not torch.isfinite(observations).all().item():
            raise ValueError("observations must contain finite values.")

        if actions.dtype == torch.bool or actions.is_floating_point() or actions.is_complex():
            raise TypeError("actions must contain integer action indices.")

        if actions.ndim != 1:
            raise ValueError("actions must have shape [batch_size].")

        if actions.shape[0] != observations.shape[0]:
            raise ValueError(
                "observations and actions must have matching batch sizes."
            )

        if actions.device != observations.device:
            raise ValueError("observations and actions must be on the same device.")

        try:
            model_device = next(model.parameters()).device
        except StopIteration as error:
            raise ValueError("model must contain trainable parameters.") from error

        if observations.device != model_device:
            raise ValueError(
                "observations must be on the same device as the model."
            )

        trainable_parameters = {
            id(parameter)
            for parameter in model.parameters()
            if parameter.requires_grad
        }
        optimizer_parameters = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

        if not trainable_parameters:
            raise ValueError("model must contain trainable parameters.")

        if not trainable_parameters.intersection(optimizer_parameters):
            raise ValueError(
                "optimizer must contain at least one trainable model parameter."
            )

        actions = actions.to(dtype=torch.long)

        previous_training_mode = model.training
        model.train()

        try:
            logits = model(observations)

            if not isinstance(logits, torch.Tensor):
                raise TypeError("Policy model must return a logits tensor.")

            if logits.ndim != 2:
                raise ValueError(
                    "Policy logits must have shape [batch_size, action_dim]."
                )

            if logits.shape[0] != observations.shape[0]:
                raise ValueError(
                    "Policy logits and observations must have matching batch sizes."
                )

            if logits.shape[1] == 0:
                raise ValueError("Policy must produce at least one action logit.")

            if logits.device != observations.device:
                raise ValueError(
                    "Policy logits must be on the same device as observations."
                )

            if not logits.is_floating_point():
                raise TypeError("Policy logits must have a floating-point dtype.")

            if not torch.isfinite(logits).all().item():
                raise ValueError("Policy logits must contain finite values.")

            if (actions < 0).any().item() or (
                actions >= logits.shape[1]
            ).any().item():
                raise ValueError(
                    "An expert action index is outside the policy action range."
                )

            loss = F.cross_entropy(logits, actions)
            accuracy = (logits.argmax(dim=1) == actions).float().mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            return {
                "loss": float(loss.detach().item()),
                "accuracy": float(accuracy.detach().item()),
                "samples": float(observations.shape[0]),
            }
        finally:
            model.train(previous_training_mode)