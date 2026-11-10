"""Evaluation utilities for discrete-action behaviour cloning."""

from collections.abc import Iterable, Mapping

import torch
from torch import nn
from torch.nn import functional as F


class ImitationEvaluator:
    """Evaluate policy predictions against expert demonstrations."""

    @staticmethod
    def evaluate(
        model: nn.Module,
        batches: Iterable[Mapping[str, torch.Tensor]],
    ) -> dict[str, float]:
        """Evaluate a policy without modifying its parameters."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        if isinstance(batches, (str, bytes, Mapping)):
            raise TypeError("batches must be an iterable of batch dictionaries.")

        try:
            model_device = next(model.parameters()).device
        except StopIteration as error:
            raise ValueError("model must contain parameters.") from error

        previous_training_mode = model.training
        model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        try:
            with torch.no_grad():
                for batch in batches:
                    if not isinstance(batch, Mapping):
                        raise TypeError("Each batch must be a mapping.")

                    if "observations" not in batch or "actions" not in batch:
                        raise ValueError(
                            "Each batch must contain 'observations' and 'actions'."
                        )

                    observations = batch["observations"]
                    actions = batch["actions"]

                    if not isinstance(observations, torch.Tensor):
                        raise TypeError("observations must be a torch.Tensor.")

                    if not isinstance(actions, torch.Tensor):
                        raise TypeError("actions must be a torch.Tensor.")

                    if (
                        not observations.is_floating_point()
                        or observations.is_complex()
                    ):
                        raise TypeError(
                            "observations must have a floating-point dtype."
                        )

                    if observations.ndim != 2:
                        raise ValueError(
                            "observations must have shape "
                            "[batch_size, observation_dim]."
                        )

                    if observations.shape[0] == 0 or observations.shape[1] == 0:
                        raise ValueError("observations cannot have an empty dimension.")

                    if not torch.isfinite(observations).all().item():
                        raise ValueError("observations must contain finite values.")

                    if (
                        actions.dtype == torch.bool
                        or actions.is_floating_point()
                        or actions.is_complex()
                    ):
                        raise TypeError("actions must contain integer action indices.")

                    if actions.ndim != 1:
                        raise ValueError(
                            "actions must have shape [batch_size]."
                        )

                    if actions.shape[0] != observations.shape[0]:
                        raise ValueError(
                            "observations and actions must have matching batch sizes."
                        )

                    if observations.device != model_device:
                        raise ValueError(
                            "observations must be on the same device as the model."
                        )

                    if actions.device != observations.device:
                        raise ValueError(
                            "observations and actions must be on the same device."
                        )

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
                        raise TypeError(
                            "Policy logits must have a floating-point dtype."
                        )

                    if not torch.isfinite(logits).all().item():
                        raise ValueError("Policy logits must contain finite values.")

                    actions = actions.to(dtype=torch.long)

                    if (actions < 0).any().item() or (
                        actions >= logits.shape[1]
                    ).any().item():
                        raise ValueError(
                            "An expert action index is outside the policy action range."
                        )

                    batch_size = observations.shape[0]
                    loss = F.cross_entropy(logits, actions, reduction="sum")
                    predictions = logits.argmax(dim=1)

                    total_loss += float(loss.item())
                    total_correct += int((predictions == actions).sum().item())
                    total_samples += batch_size

            if total_samples == 0:
                raise ValueError("Cannot evaluate an empty collection of batches.")

            return {
                "loss": total_loss / total_samples,
                "accuracy": total_correct / total_samples,
                "samples": float(total_samples),
            }
        finally:
            model.train(previous_training_mode)