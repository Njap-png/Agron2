import torch
from torch import nn
import torch.nn.functional as F

from core.architectures.transformer.normalization import RMSNorm
from core.architectures.s4.convolution import S4Convolution


class S4Block(nn.Module):
    """Residual S4-inspired sequence modeling block."""

    def __init__(
        self,
        d_model: int,
        state_dimension: int = 16,
        expansion_factor: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if state_dimension <= 0:
            raise ValueError("state_dimension must be positive.")

        if expansion_factor <= 0:
            raise ValueError("expansion_factor must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.d_model = d_model
        self.inner_dimension = d_model * expansion_factor

        self.norm = RMSNorm(d_model)

        self.input_projection = nn.Linear(
            d_model,
            self.inner_dimension * 2,
            bias=False,
        )

        self.s4_convolution = S4Convolution(
            d_model=self.inner_dimension,
            state_dimension=state_dimension,
        )

        self.output_projection = nn.Linear(
            self.inner_dimension,
            d_model,
            bias=False,
        )

        self.dropout = nn.Dropout(dropout)

        self.feedforward_norm = RMSNorm(d_model)

        self.feedforward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError(
                "inputs must have shape [batch, sequence, d_model]."
            )

        if inputs.shape[1] == 0:
            raise ValueError("Sequence cannot be empty.")

        if inputs.shape[2] != self.d_model:
            raise ValueError(
                f"Expected dimension {self.d_model}, "
                f"received {inputs.shape[2]}."
            )

        residual = inputs

        normalized = self.norm(inputs)

        signal, gate = self.input_projection(
            normalized
        ).chunk(2, dim=-1)

        signal = self.s4_convolution(signal)

        signal = signal * F.silu(gate)

        signal = self.output_projection(signal)

        hidden_states = residual + self.dropout(signal)

        hidden_states = hidden_states + self.feedforward(
            self.feedforward_norm(hidden_states)
        )

        return hidden_states
