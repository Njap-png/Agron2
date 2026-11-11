import math

import torch
import torch.nn.functional as F
from torch import nn

from core.interfaces import LearningAlgorithmInterface


class SupervisedLearning(LearningAlgorithmInterface):
    """Supervised next-token learning for Agron's language models."""

    learning_algorithm_name = "supervised"

    def __init__(
        self,
        ignore_index: int = -100,
        gradient_clip: float | None = None,
        gradient_accumulation_steps: int = 1,
    ):
        if not isinstance(ignore_index, int) or isinstance(ignore_index, bool):
            raise TypeError("ignore_index must be an integer.")

        if (
            not isinstance(gradient_accumulation_steps, int)
            or isinstance(gradient_accumulation_steps, bool)
        ):
            raise TypeError(
                "gradient_accumulation_steps must be a positive integer."
            )

        if gradient_accumulation_steps < 1:
            raise ValueError(
                "gradient_accumulation_steps must be at least 1."
            )

        normalized_gradient_clip = None

        if gradient_clip is not None:
            if isinstance(gradient_clip, bool) or not isinstance(
                gradient_clip, (int, float)
            ):
                raise TypeError("gradient_clip must be a positive number or None.")

            try:
                normalized_gradient_clip = float(gradient_clip)
            except (OverflowError, ValueError) as exc:
                raise ValueError(
                    "gradient_clip must be finite and positive."
                ) from exc

            if not math.isfinite(normalized_gradient_clip) or normalized_gradient_clip <= 0:
                raise ValueError("gradient_clip must be finite and positive.")

        self.ignore_index = ignore_index
        self.gradient_clip = normalized_gradient_clip
        self.gradient_accumulation_steps = gradient_accumulation_steps

        # State shared across consecutive gradient-accumulation micro-batches.
        self._accumulation_micro_batches = 0
        self._accumulation_tokens = 0
        self._accumulation_model: nn.Module | None = None
        self._accumulation_optimizer: torch.optim.Optimizer | None = None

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

    def _reset_accumulation(self) -> None:
        """Clear the state of the current gradient-accumulation window."""

        self._accumulation_micro_batches = 0
        self._accumulation_tokens = 0
        self._accumulation_model = None
        self._accumulation_optimizer = None

    def _apply_accumulated_gradients(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """Normalize, validate, clip and apply accumulated gradients."""

        if self._accumulation_micro_batches < 1:
            raise RuntimeError("There are no accumulated micro-batches.")

        if self._accumulation_tokens < 1:
            raise RuntimeError("There are no accumulated valid tokens.")

        if self._accumulation_model is not model:
            raise RuntimeError("Accumulated gradients belong to a different model.")

        if self._accumulation_optimizer is not optimizer:
            raise RuntimeError(
                "Accumulated gradients belong to a different optimizer."
            )

        try:
            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]

            if not gradients:
                raise RuntimeError(
                    "Gradient accumulation produced no gradients."
                )

            # Convert summed token gradients into a token-average gradient.
            for gradient in gradients:
                gradient.div_(self._accumulation_tokens)

            if not all(
                torch.isfinite(gradient).all().item()
                for gradient in gradients
            ):
                raise FloatingPointError(
                    "Accumulated gradients contain non-finite values."
                )

            if self.gradient_clip is not None:
                gradient_norm = nn.utils.clip_grad_norm_(
                    model.parameters(),
                    self.gradient_clip,
                )
            else:
                gradient_norm = torch.linalg.vector_norm(
                    torch.stack([
                        torch.linalg.vector_norm(gradient.detach())
                        for gradient in gradients
                    ])
                )

            if not torch.isfinite(gradient_norm).all().item():
                raise FloatingPointError(
                    "Accumulated gradient norm is not finite."
                )

            optimizer.step()
            result = float(gradient_norm.detach().item())

        except Exception:
            optimizer.zero_grad(set_to_none=True)
            self._reset_accumulation()
            raise

        self._reset_accumulation()
        return result

    def flush_accumulation(self) -> dict[str, float] | None:
        """Apply a pending partial accumulation window, if one exists."""

        if self._accumulation_micro_batches == 0:
            return None

        model = self._accumulation_model
        optimizer = self._accumulation_optimizer

        if model is None or optimizer is None:
            raise RuntimeError("Accumulation state is incomplete.")

        micro_batches = self._accumulation_micro_batches
        tokens = self._accumulation_tokens

        gradient_norm = self._apply_accumulated_gradients(
            model,
            optimizer,
        )

        return {
            "optimizer_step": 1.0,
            "gradient_norm": gradient_norm,
            "accumulated_micro_batches": float(micro_batches),
            "accumulated_tokens": float(tokens),
        }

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

        if self._accumulation_micro_batches > 0:
            if self._accumulation_model is not model:
                raise RuntimeError(
                    "Cannot change models while gradient accumulation is pending. "
                    "Flush the current accumulation window first."
                )

            if self._accumulation_optimizer is not optimizer:
                raise RuntimeError(
                    "Cannot change optimizers while gradient accumulation is pending. "
                    "Flush the current accumulation window first."
                )
        else:
            optimizer.zero_grad(set_to_none=True)
            self._accumulation_model = model
            self._accumulation_optimizer = optimizer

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

        valid_tokens = int(targets.ne(self.ignore_index).sum().item())

        if valid_tokens == 0:
            raise ValueError("Batch contains no valid next-token targets.")

        # Sum token losses so that micro-batches with different numbers
        # of valid tokens receive the correct relative weighting.
        loss_sum = F.cross_entropy(
            predictions.reshape(-1, predictions.size(-1)),
            targets.reshape(-1).long(),
            ignore_index=self.ignore_index,
            reduction="sum",
        )

        if not torch.isfinite(loss_sum).item():
            raise FloatingPointError("Supervised learning loss is not finite.")

        loss_value = float((loss_sum.detach() / valid_tokens).item())

        if not math.isfinite(loss_value):
            raise FloatingPointError("Training produced a non-finite loss.")

        try:
            loss_sum.backward()
        except Exception:
            optimizer.zero_grad(set_to_none=True)
            self._reset_accumulation()
            raise

        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]

        if not gradients:
            optimizer.zero_grad(set_to_none=True)
            self._reset_accumulation()
            raise RuntimeError("Supervised learning produced no gradients.")

        if not all(
            torch.isfinite(gradient).all().item()
            for gradient in gradients
        ):
            optimizer.zero_grad(set_to_none=True)
            self._reset_accumulation()
            raise FloatingPointError(
                "Supervised learning produced non-finite gradients."
            )

        self._accumulation_micro_batches += 1
        self._accumulation_tokens += valid_tokens

        accumulated_micro_batches = self._accumulation_micro_batches
        accumulated_tokens = self._accumulation_tokens

        optimizer_step = 0.0
        gradient_norm = 0.0

        if (
            self._accumulation_micro_batches
            >= self.gradient_accumulation_steps
        ):
            gradient_norm = self._apply_accumulated_gradients(
                model,
                optimizer,
            )
            optimizer_step = 1.0

        return {
            "loss": loss_value,
            "tokens": float(valid_tokens),
            "gradient_norm": gradient_norm,
            "optimizer_step": optimizer_step,
            "accumulated_micro_batches": float(
                accumulated_micro_batches
                if optimizer_step == 0.0
                else 0
            ),
            "accumulated_tokens": float(
                accumulated_tokens
                if optimizer_step == 0.0
                else 0
            ),
        }
