import math

import torch
from torch import nn
from torch.nn import functional as F


class RWKVTimeMixing(nn.Module):
    """
    RWKV-4-inspired time mixing with a stable causal WKV recurrence.
    """

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.0,
        initial_decay: float = 0.9,
    ):
        super().__init__()

        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError("d_model must be an integer.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in [0, 1).")

        if (
            isinstance(initial_decay, bool)
            or not isinstance(initial_decay, (int, float))
            or not math.isfinite(initial_decay)
            or not 0.0 < initial_decay < 1.0
        ):
            raise ValueError("initial_decay must be in (0, 1).")

        self.d_model = d_model

        decay_logit = math.log(
            initial_decay / (1.0 - initial_decay)
        )

        self.time_mix_r = nn.Parameter(torch.full((d_model,), 0.5))
        self.time_mix_k = nn.Parameter(torch.full((d_model,), 0.5))
        self.time_mix_v = nn.Parameter(torch.full((d_model,), 0.5))

        self.time_decay = nn.Parameter(
            torch.full((d_model,), decay_logit)
        )

        self.time_first = nn.Parameter(torch.zeros(d_model))

        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    def _weighted_key_value(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stable causal weighted key-value recurrence.

        The current-token bonus affects the output calculation only.
        It is deliberately excluded from the persistent recurrent state.
        """

        batch_size, sequence_length, channels = key.shape

        key = key.float()
        value = value.float()

        log_decay = torch.log(
            torch.sigmoid(self.time_decay.float()).clamp_min(1e-7)
        )

        time_first = self.time_first.float()

        numerator = torch.zeros(
            batch_size,
            channels,
            device=key.device,
            dtype=torch.float32,
        )

        denominator = torch.zeros_like(numerator)

        maximum = torch.full_like(
            numerator,
            float("-inf"),
        )

        outputs = []

        for position in range(sequence_length):
            current_key = key[:, position, :]
            current_value = value[:, position, :]

            # Decay the accumulated information from previous tokens.
            decayed_maximum = maximum + log_decay

            # Include the current token with its time-first bonus
            # when calculating this position's output.
            current_output_key = current_key + time_first

            output_maximum = torch.maximum(
                decayed_maximum,
                current_output_key,
            )

            old_output_scale = torch.exp(
                decayed_maximum - output_maximum
            )

            current_output_scale = torch.exp(
                current_output_key - output_maximum
            )

            output_numerator = (
                old_output_scale * numerator
                + current_output_scale * current_value
            )

            output_denominator = (
                old_output_scale * denominator
                + current_output_scale
            )

            outputs.append(
                output_numerator
                / output_denominator.clamp_min(1e-12)
            )

            # Update persistent state WITHOUT the time-first bonus.
            state_maximum = torch.maximum(
                decayed_maximum,
                current_key,
            )

            old_state_scale = torch.exp(
                decayed_maximum - state_maximum
            )

            current_state_scale = torch.exp(
                current_key - state_maximum
            )

            numerator = (
                old_state_scale * numerator
                + current_state_scale * current_value
            )

            denominator = (
                old_state_scale * denominator
                + current_state_scale
            )

            maximum = state_maximum

        return torch.stack(outputs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input and output shape: [batch, sequence, d_model].
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape [batch, sequence, d_model]."
            )

        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("Batch and sequence cannot be empty.")

        if x.shape[2] != self.d_model:
            raise ValueError(
                f"Expected {self.d_model} features, got {x.shape[2]}."
            )

        if not x.is_floating_point():
            raise TypeError("Input must be floating point.")

        if not torch.isfinite(x).all():
            raise ValueError("Input contains non-finite values.")

        shifted = F.pad(
            x[:, :-1, :],
            (0, 0, 1, 0),
        )

        mixed_r = (
            x * self.time_mix_r
            + shifted * (1.0 - self.time_mix_r)
        )

        mixed_k = (
            x * self.time_mix_k
            + shifted * (1.0 - self.time_mix_k)
        )

        mixed_v = (
            x * self.time_mix_v
            + shifted * (1.0 - self.time_mix_v)
        )

        receptance = torch.sigmoid(
            self.receptance(mixed_r)
        )

        key = self.key(mixed_k)
        value = self.value(mixed_v)

        weighted_value = self._weighted_key_value(
            key,
            value,
        ).to(dtype=x.dtype)

        output = receptance * weighted_value

        output = self.output(output)

        return self.dropout(output)
