import torch
from torch import nn
import torch.nn.functional as F

from core.architectures.transformer.normalization import RMSNorm
from core.architectures.mamba.selective_scan import SelectiveStateSpace


class MambaBlock(nn.Module):
    """Input-dependent selective state-space sequence block."""

    def __init__(
        self,
        d_model: int,
        state_dimension: int = 16,
        expansion_factor: int = 2,
        convolution_kernel: int = 4,
        dt_rank: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if state_dimension <= 0:
            raise ValueError("state_dimension must be positive.")

        if expansion_factor <= 0:
            raise ValueError("expansion_factor must be positive.")

        if convolution_kernel <= 0:
            raise ValueError("convolution_kernel must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.d_model = d_model
        self.inner_dimension = d_model * expansion_factor
        self.convolution_kernel = convolution_kernel

        if dt_rank is None:
            dt_rank = max(1, (self.inner_dimension + 15) // 16)

        self.norm = RMSNorm(d_model)

        # Produces the signal branch and gating branch.
        self.input_projection = nn.Linear(
            d_model,
            self.inner_dimension * 2,
            bias=False,
        )

        # Depthwise convolution operates independently on channels.
        self.causal_convolution = nn.Conv1d(
            in_channels=self.inner_dimension,
            out_channels=self.inner_dimension,
            kernel_size=convolution_kernel,
            groups=self.inner_dimension,
            padding=0,
            bias=True,
        )

        self.selective_state_space = SelectiveStateSpace(
            inner_dimension=self.inner_dimension,
            state_dimension=state_dimension,
            dt_rank=dt_rank,
        )

        self.output_projection = nn.Linear(
            self.inner_dimension,
            d_model,
            bias=False,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:

        if inputs.ndim != 3:
            raise ValueError(
                "inputs must have shape [batch, sequence, d_model]."
            )

        if inputs.shape[1] == 0:
            raise ValueError("Sequence cannot be empty.")

        if inputs.shape[2] != self.d_model:
            raise ValueError(
                f"Expected hidden dimension {self.d_model}, "
                f"received {inputs.shape[2]}."
            )

        residual = inputs

        normalized = self.norm(inputs)

        projected = self.input_projection(normalized)

        signal, gate = projected.chunk(2, dim=-1)

        # Conv1d expects [batch, channels, sequence].
        signal = signal.transpose(1, 2)

        # Left padding only preserves causal behavior.
        signal = F.pad(
            signal,
            (self.convolution_kernel - 1, 0),
        )

        signal = self.causal_convolution(signal)

        signal = signal.transpose(1, 2)

        signal = F.silu(signal)

        signal = self.selective_state_space(signal)

        # Input-dependent gating.
        signal = signal * F.silu(gate)

        signal = self.output_projection(signal)

        signal = self.dropout(signal)

        return residual + signal
