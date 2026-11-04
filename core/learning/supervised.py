import math

import torch
import torch.nn.functional as F
from torch import nn

from core.interfaces import LearningAlgorithmInterface


class SupervisedLearning(LearningAlgorithmInterface):
    """Supervised next-token learning for Agron's language models."""

    learning_algorithm_name = "supervised"

    def __init__(self, ignore_index: int = -100):
        if not isinstance(ignore_index, int) or isinstance(ignore_index, bool):
            raise TypeError("ignore_index must be an integer.")

        self.ignore_index = ignore_index

    @staticmethod
    def _extract_logits(output: object) -> torch.Tensor:
        """Support Agron ModelOutput, dictionaries and raw tensors."""

        if isinstance(output, torch.Tensor):
            logits = output
        elif isinstance(output, dict):
            logits = output.get("logits")
        else:
            logits = getattr(output, "logits", None)

        if not isinstance(logits, torch.Tensor):
            raise TypeError("Model output must contain a logits tensor.")

        if logits.ndim != 3:
            raise ValueError(
                "Model logits must have shape [batch, sequence, vocabulary]."
            )

        return logits

    def train_step(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer.")

        if not isinstance(batch, dict):
            raise TypeError("batch must be a dictionary.")

        if "input_ids" not in batch or "labels" not in batch:
            raise ValueError(
                "batch must contain 'input_ids' and 'labels'."
            )

        input_ids = batch["input_ids"]
        labels = batch["labels"]

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a PyTorch tensor.")

        if not isinstance(labels, torch.Tensor):
            raise TypeError("labels must be a PyTorch tensor.")

        if input_ids.ndim != 2 or labels.ndim != 2:
            raise ValueError(
                "input_ids and labels must have shape [batch, sequence]."
            )

        if input_ids.shape != labels.shape:
            raise ValueError("input_ids and labels must have matching shapes.")

        if input_ids.shape[0] < 1 or input_ids.shape[1] < 2:
            raise ValueError(
                "A batch must contain at least one sequence of two tokens."
            )

        if input_ids.dtype not in (
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
        ):
            raise TypeError("input_ids must contain integer token IDs.")

        if labels.dtype not in (
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
        ):
            raise TypeError("labels must contain integer token IDs.")

        if input_ids.device != labels.device:
            raise ValueError("input_ids and labels must be on the same device.")

        if input_ids.device != next(model.parameters(), input_ids).device:
            raise ValueError("Batch tensors must be on the model's device.")

        # Predict token t+1 using the representation at position t.
        optimizer.zero_grad(set_to_none=True)

        model.train()
        output = model(input_ids)
        logits = self._extract_logits(output)

        if logits.shape[:2] != input_ids.shape:
            raise ValueError(
                "Model logits batch and sequence dimensions "
                "must match input_ids."
            )

        if logits.device != labels.device:
            raise ValueError("Model logits and labels must share a device.")

        predictions = logits[:, :-1, :].contiguous()
        targets = labels[:, 1:].contiguous()

        valid_tokens = targets.ne(self.ignore_index).sum().item()

        if valid_tokens == 0:
            raise ValueError("Batch contains no valid next-token targets.")

        loss = F.cross_entropy(
            predictions.reshape(-1, predictions.size(-1)),
            targets.reshape(-1).long(),
            ignore_index=self.ignore_index,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError("Supervised learning loss is not finite.")

        loss.backward()

        optimizer.step()

        loss_value = float(loss.detach().item())

        if not math.isfinite(loss_value):
            raise FloatingPointError("Training produced a non-finite loss.")

        return {
            "loss": loss_value,
            "tokens": float(valid_tokens),
        }
