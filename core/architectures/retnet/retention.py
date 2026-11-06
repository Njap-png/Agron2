import math

import torch
from torch import nn


class MultiScaleRetention(nn.Module):
    """
    RetNet-inspired multi-head causal retention.

    Each head uses a different exponential decay rate.
    The parallel implementation constructs a causal retention matrix.

    Input:  [batch, sequence, d_model]
    Output: [batch, sequence, d_model]
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_bias: bool = True,
    ):
        super().__init__()

        if d_model <= 0 or n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive.")

        if d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        if not isinstance(dropout, (int, float)) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv_projection = nn.Linear(
            d_model,
            3 * d_model,
            bias=use_bias,
        )

        self.gate_projection = nn.Linear(
            d_model,
            d_model,
            bias=use_bias,
        )

        self.output_projection = nn.Linear(
            d_model,
            d_model,
            bias=use_bias,
        )

        self.dropout = nn.Dropout(dropout)

        # Different heads retain information over different time scales.
        head_indices = torch.arange(n_heads, dtype=torch.float32)

        decay_rates = 1.0 - torch.pow(
            2.0,
            -(5.0 + head_indices),
        )

        self.register_buffer(
            "decay_rates",
            decay_rates,
            persistent=True,
        )

    def _build_decay_mask(
        self,
        sequence_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build the causal, head-specific relative-position decay matrix."""

        positions = torch.arange(
            sequence_length,
            device=device,
        )

        distances = (
            positions.unsqueeze(1) - positions.unsqueeze(0)
        )

        causal_mask = distances >= 0

        distances = distances.clamp(min=0).to(dtype=dtype)

        decay_rates = self.decay_rates.to(
            device=device,
            dtype=dtype,
        )

        decay = decay_rates.view(
            self.n_heads, 1, 1
        ).pow(
            distances.unsqueeze(0)
        )

        return decay * causal_mask.unsqueeze(0).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply parallel causal multi-scale retention.
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape [batch, sequence, d_model]."
            )

        batch_size, sequence_length, channels = x.shape

        if sequence_length == 0:
            raise ValueError("Input sequence cannot be empty.")

        if channels != self.d_model:
            raise ValueError(
                f"Expected {self.d_model} features, got {channels}."
            )

        qkv = self.qkv_projection(x)

        qkv = qkv.reshape(
            batch_size,
            sequence_length,
            3,
            self.n_heads,
            self.head_dim,
        )

        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Calculate retention scores in a head-specific causal matrix.
        scores = torch.matmul(
            q,
            k.transpose(-2, -1),
        ) / math.sqrt(self.head_dim)

        decay = self._build_decay_mask(
            sequence_length=sequence_length,
            device=x.device,
            dtype=scores.dtype,
        )

        retention_weights = scores * decay.unsqueeze(0)

        # Aggregate values using the parallel retention weights.
        retained = torch.matmul(
            retention_weights,
            v,
        )

        retained = retained.transpose(1, 2).contiguous()

        retained = retained.reshape(
            batch_size,
            sequence_length,
            self.d_model,
        )

        # Gated output transformation.
        gate = torch.sigmoid(self.gate_projection(x))

        output = retained * gate
        output = self.output_projection(output)
        output = self.dropout(output)

        return output
