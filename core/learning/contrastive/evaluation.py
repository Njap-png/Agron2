"""Evaluation utilities for self-supervised contrastive learning."""

from collections.abc import Iterable, Mapping

import torch
from torch import nn


class ContrastiveEvaluator:
    """Evaluate contrastive representations without updating the model."""

    @staticmethod
    def evaluate(
        model: nn.Module,
        batches: Iterable[Mapping[str, torch.Tensor]],
    ) -> dict[str, float]:
        """Calculate sample-weighted contrastive validation loss."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        if isinstance(batches, (str, bytes, Mapping)):
            raise TypeError(
                "batches must be an iterable of batch mappings."
            )

        if not callable(getattr(model, "contrastive_loss", None)):
            raise TypeError(
                "model must implement a callable contrastive_loss method."
            )

        try:
            model_parameters = list(model.parameters())
        except Exception as error:
            raise ValueError("Could not inspect model parameters.") from error

        if not model_parameters:
            raise ValueError("model must contain parameters.")

        model_device = model_parameters[0].device

        if any(
            parameter.device != model_device
            for parameter in model_parameters
        ):
            raise ValueError("All model parameters must be on the same device.")

        previous_training_mode = model.training
        model.eval()

        total_loss = 0.0
        total_samples = 0

        try:
            with torch.no_grad():
                for batch in batches:
                    if not isinstance(batch, Mapping):
                        raise TypeError("Each batch must be a mapping.")

                    if (
                        "first_view" not in batch
                        or "second_view" not in batch
                    ):
                        raise ValueError(
                            "Each batch must contain "
                            "'first_view' and 'second_view'."
                        )

                    first_view = batch["first_view"]
                    second_view = batch["second_view"]

                    for name, view in (
                        ("first_view", first_view),
                        ("second_view", second_view),
                    ):
                        if not isinstance(view, torch.Tensor):
                            raise TypeError(
                                f"{name} must be a torch.Tensor."
                            )

                        if (
                            not view.is_floating_point()
                            or view.is_complex()
                        ):
                            raise TypeError(
                                f"{name} must have a real floating-point dtype."
                            )

                        if view.ndim != 2:
                            raise ValueError(
                                f"{name} must have shape "
                                "[batch_size, input_dim]."
                            )

                        if (
                            view.shape[0] == 0
                            or view.shape[1] == 0
                        ):
                            raise ValueError(
                                f"{name} cannot have an empty dimension."
                            )

                        if not torch.isfinite(view).all().item():
                            raise ValueError(
                                f"{name} must contain finite values."
                            )

                        if view.device != model_device:
                            raise ValueError(
                                f"{name} must be on the same device as the model."
                            )

                    if first_view.shape != second_view.shape:
                        raise ValueError(
                            "Both views must have identical batch "
                            "and feature dimensions."
                        )

                    if first_view.dtype != second_view.dtype:
                        raise ValueError(
                            "Both views must have the same dtype."
                        )

                    if first_view.shape[0] < 2:
                        raise ValueError(
                            "Contrastive evaluation requires at least "
                            "two paired examples per batch."
                        )

                    loss = model.contrastive_loss(
                        first_view,
                        second_view,
                    )

                    if not isinstance(loss, torch.Tensor):
                        raise TypeError(
                            "contrastive_loss must return a PyTorch tensor."
                        )

                    if loss.ndim != 0:
                        raise ValueError(
                            "Contrastive loss must be a scalar tensor."
                        )

                    if not loss.is_floating_point():
                        raise TypeError(
                            "Contrastive loss must have a floating-point dtype."
                        )

                    if not torch.isfinite(loss).item():
                        raise ValueError(
                            "Contrastive loss must be finite."
                        )

                    batch_size = first_view.shape[0]

                    total_loss += float(loss.item()) * batch_size
                    total_samples += batch_size

            if total_samples == 0:
                raise ValueError(
                    "Cannot evaluate an empty collection of batches."
                )

            return {
                "loss": total_loss / total_samples,
                "samples": float(total_samples),
            }
        finally:
            model.train(previous_training_mode)
