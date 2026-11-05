import math

import torch
from torch import nn
from torch.nn import functional as F


class RWKVChannelMixing(nn.Module):
    """RWKV-4-inspired channel-mixing module."""

    def __init__(
        self,
        d_model: int,
        expansion_factor: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()

        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError("d_model must be an integer.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if (
            isinstance(expansion_factor, bool)
            or not isinstance(expansion_factor, int)
            or expansion_factor <= 0
        ):
            raise ValueError(
                "expansion_factor must be a positive integer."
            )

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in [0, 1).")

        self.d_model = d_model
        self.d_ff = d_model * expansion_factor

        self.time_mix_k = nn.Parameter(
            torch.full((d_model,), 0.5)
        )

        self.time_mix_r = nn.Parameter(
            torch.full((d_model,), 0.5)
        )

        self.key = nn.Linear(
            d_model,
            self.d_ff,
            bias=False,
        )

        self.value = nn.Linear(
            self.d_ff,
            d_model,
            bias=False,
        )

        self.receptance = nn.Linear(
            d_model,
            d_model,
            bias=False,
        )

        self.dropout = nn.Dropout(dropout)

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
            raise ValueError(
                "Batch and sequence dimensions cannot be empty."
            )

        if x.shape[2] != self.d_model:
            raise ValueError(
                f"Expected {self.d_model} features, "
                f"got {x.shape[2]}."
            )

        if not x.is_floating_point():
            raise TypeError("Input must be floating point.")

        if not torch.isfinite(x).all():
            raise ValueError("Input contains non-finite values.")

        shifted = F.pad(
            x[:, :-1, :],
            (0, 0, 1, 0),
        )

        mixed_k = (
            x * self.time_mix_k
            + shifted * (1.0 - self.time_mix_k)
        )

        mixed_r = (
            x * self.time_mix_r
            + shifted * (1.0 - self.time_mix_r)
        )

        key = self.key(mixed_k)

        # RWKV channel-mixing activation.
        activated_key = F.relu(key).square()

        value = self.value(activated_key)

        receptance = torch.sigmoid(
            self.receptance(mixed_r)
        )

        output = receptance * value

        return self.dropout(output)
