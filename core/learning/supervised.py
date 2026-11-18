import math
from contextlib import nullcontext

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
        mixed_precision: str = 'none',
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
        if not isinstance(mixed_precision, str):
            raise TypeError("mixed_precision must be a string.")

        if mixed_precision not in ("none", "fp16", "bf16"):
            raise ValueError(
                "mixed_precision must be 'none', 'fp16', or 'bf16'."
            )

        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.mixed_precision = mixed_precision
        self._grad_scaler = None

        # State shared across consecutive gradient-accumulation micro-batches.
        self._accumulation_micro_batches = 0
        self._accumulation_tokens = 0
        self._accumulation_model: nn.Module | None = None
        self._accumulation_optimizer: torch.optim.Optimizer | None = None

    def _autocast_context(self, device: torch.device):
        if self.mixed_precision == "none":
            return nullcontext()

        dtype = (
            torch.float16
            if self.mixed_precision == "fp16"
            else torch.bfloat16
        )
        return torch.autocast(device_type=device.type, dtype=dtype)

    def _get_grad_scaler(self):
        if self._grad_scaler is None:
            self._grad_scaler = torch.amp.GradScaler(
                device="cuda",
                enabled=True,
            )
        return self._grad_scaler

    def _update_grad_scaler(self, scaler) -> None:
        """Update GradScaler and discard it if its internal state becomes invalid."""
        try:
            scaler.update()
        except Exception:
            self._grad_scaler = None
            raise

    def _validate_mixed_precision_device(self, device: torch.device) -> None:
        """Reject mixed-precision modes unsupported by the execution device."""

        if self.mixed_precision == "none":
            return

        if device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"{self.mixed_precision} mixed precision is not supported "
                f"on device type '{device.type}'."
            )

        if self.mixed_precision == "fp16" and device.type != "cuda":
            raise ValueError(
                "FP16 mixed precision requires a CUDA device."
            )

        if (
            self.mixed_precision == "bf16"
            and device.type == "cuda"
            and not torch.cuda.is_bf16_supported()
        ):
            raise ValueError(
                "BF16 mixed precision requires CUDA hardware with BF16 support."
            )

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
    ) -> tuple[float, bool]:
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

        scaler = self._get_grad_scaler() if self.mixed_precision == "fp16" else None
        scaler_update_pending = False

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

            # FP16 gradients must be unscaled before normalization or clipping.
            if scaler is not None:
                scaler.unscale_(optimizer)
                scaler_update_pending = True

            # Convert summed token gradients into a token-average gradient.
            for gradient in gradients:
                gradient.div_(self._accumulation_tokens)

            gradients_finite = all(
                torch.isfinite(gradient).all().item()
                for gradient in gradients
            )

            if not gradients_finite:
                if scaler is None:
                    raise FloatingPointError(
                        "Accumulated gradients contain non-finite values."
                    )

                # GradScaler recorded the overflow during unscale_.
                # Skip the optimizer update and reduce the scaling factor.
                scaler.step(optimizer)
                scaler_update_pending = False
                self._update_grad_scaler(scaler)
                optimizer.zero_grad(set_to_none=True)
                self._reset_accumulation()
                return float("inf"), False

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

            if scaler is not None:
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler_update_pending = False
                self._update_grad_scaler(scaler)

                # A reduced scale indicates that GradScaler skipped the update.
                optimizer_updated = scaler.get_scale() >= old_scale
            else:
                optimizer.step()
                optimizer_updated = True

            result = float(gradient_norm.detach().item())

        except Exception:
            # Clear GradScaler's per-optimizer state if unscale_ was completed
            # but the normal scaler update path did not finish.
            if scaler is not None and scaler_update_pending:
                try:
                    scaler.update()
                except Exception:
                    self._grad_scaler = None

            optimizer.zero_grad(set_to_none=True)
            self._reset_accumulation()
            raise

        self._reset_accumulation()
        return result, optimizer_updated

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

        gradient_norm, optimizer_updated = self._apply_accumulated_gradients(
            model,
            optimizer,
        )

        return {
            "optimizer_step": float(optimizer_updated),
            "optimizer_step_skipped": float(not optimizer_updated),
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

        self._validate_mixed_precision_device(input_ids.device)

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

        try:
            model.train()
            with self._autocast_context(input_ids.device):
                output = model(input_ids)
                logits = self._extract_logits(output)

                if logits.shape[:2] != input_ids.shape:
                    raise ValueError(
                        "Model logits batch and sequence dimensions "
                        "must match input_ids."
                    )

                if logits.device != labels.device:
                    raise ValueError(
                        "Model logits and labels must share a device."
                    )

                predictions = logits[:, :-1, :].contiguous()
                targets = labels[:, 1:].contiguous()

                valid_tokens = int(
                    targets.ne(self.ignore_index).sum().item()
                )

                if valid_tokens == 0:
                    raise ValueError(
                        "Batch contains no valid next-token targets."
                    )

                # Sum token losses so micro-batches with different valid-token
                # counts receive the correct relative weighting.
                loss_sum = F.cross_entropy(
                    predictions.reshape(-1, predictions.size(-1)),
                    targets.reshape(-1).long(),
                    ignore_index=self.ignore_index,
                    reduction="sum",
                )

            if not torch.isfinite(loss_sum).item():
                raise FloatingPointError(
                    "Supervised learning loss is not finite."
                )

            loss_value = float(
                (loss_sum.detach() / valid_tokens).item()
            )

            if not math.isfinite(loss_value):
                raise FloatingPointError(
                    "Training produced a non-finite loss."
                )

        except Exception:
            # A failed forward pass or loss calculation invalidates the
            # entire accumulation window, including earlier micro-batches.
            optimizer.zero_grad(set_to_none=True)
            self._reset_accumulation()
            raise

        scaler = self._get_grad_scaler() if self.mixed_precision == "fp16" else None

        try:
            if scaler is not None:
                scaler.scale(loss_sum).backward()
            else:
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

        # FP16 gradients are scaled and are validated after scaler.unscale_()
        # at the optimizer-update boundary.
        if scaler is None and not all(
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
        optimizer_step_skipped = 0.0
        gradient_norm = 0.0

        if (
            self._accumulation_micro_batches
            >= self.gradient_accumulation_steps
        ):
            gradient_norm, optimizer_updated = self._apply_accumulated_gradients(
                model,
                optimizer,
            )
            optimizer_step = float(optimizer_updated)
            optimizer_step_skipped = float(not optimizer_updated)

        return {
            "loss": loss_value,
            "tokens": float(valid_tokens),
            "gradient_norm": gradient_norm,
            "optimizer_step": optimizer_step,
            "optimizer_step_skipped": optimizer_step_skipped,
            "accumulated_micro_batches": float(
                self._accumulation_micro_batches
            ),
            "accumulated_tokens": float(
                self._accumulation_tokens
            ),
        }
