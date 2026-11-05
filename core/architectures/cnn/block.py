import torch
from torch import nn
import torch.nn.functional as F

from core.architectures.transformer.normalization import RMSNorm


class CausalConvBlock(nn.Module):
    """
    Causal 1D convolution block for sequence modelling.

    Left padding ensures that each position can only use
    the current token and preceding tokens.
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()

        if (
            isinstance(d_model, bool)
            or not isinstance(d_model, int)
            or d_model <= 0
        ):
            raise ValueError("d_model must be a positive integer.")

        for name, value in (
            ("kernel_size", kernel_size),
            ("dilation", dilation),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in the range [0, 1).")

        activations = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
        }

        if activation not in activations:
            raise ValueError(
                f"Unsupported activation: {activation}"
            )

        self.d_model = d_model
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.left_padding = dilation * (kernel_size - 1)

        self.norm = RMSNorm(d_model)

        self.convolution = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

        self.activation = activations[activation]()
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError("hidden_states must be a PyTorch tensor.")

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch, sequence, d_model]."
            )

        if hidden_states.shape[0] == 0 or hidden_states.shape[1] == 0:
            raise ValueError("Batch and sequence dimensions cannot be empty.")

        if hidden_states.shape[2] != self.d_model:
            raise ValueError(
                f"Expected hidden dimension {self.d_model}, "
                f"received {hidden_states.shape[2]}."
            )

        residual = hidden_states

        normalized = self.norm(hidden_states)

        # Conv1d expects [batch, channels, sequence].
        convolution_input = normalized.transpose(1, 2)

        # Pad only on the left to preserve causality.
        convolution_input = F.pad(
            convolution_input,
            (self.left_padding, 0),
        )

        output = self.convolution(convolution_input)
        output = output.transpose(1, 2)

        output = self.activation(output)
        output = self.dropout(output)

        return residual + output
