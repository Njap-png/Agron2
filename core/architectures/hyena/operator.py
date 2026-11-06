import torch
from torch import nn

from core.architectures.hyena.filters import ImplicitFilter


class HyenaOperator(nn.Module):
    """Hyena-inspired gated long convolution operator."""

    def __init__(
        self,
        d_model: int,
        max_length: int,
        filter_hidden_dimension: int = 64,
        filter_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.d_model = d_model
        self.max_length = max_length

        self.input_projection = nn.Linear(
            d_model,
            2 * d_model,
        )

        self.filter_generator = ImplicitFilter(
            d_model=d_model,
            max_length=max_length,
            filter_hidden_dimension=filter_hidden_dimension,
            filter_layers=filter_layers,
            dropout=dropout,
        )

        self.output_projection = nn.Linear(
            d_model,
            d_model,
        )

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def causal_convolution(
        inputs: torch.Tensor,
        kernel: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply causal convolution independently to each channel.

        inputs: [batch, sequence, channels]
        kernel: [sequence, channels]
        returns: [batch, sequence, channels]
        """

        batch_size, length, channels = inputs.shape

        if kernel.shape != (length, channels):
            raise ValueError(
                "Kernel shape must match the input sequence "
                "length and channel dimension."
            )

        fft_length = 1 << (2 * length - 2).bit_length()

        input_frequency = torch.fft.rfft(
            inputs,
            n=fft_length,
            dim=1,
        )

        kernel_frequency = torch.fft.rfft(
            kernel,
            n=fft_length,
            dim=0,
        )

        convolved = torch.fft.irfft(
            input_frequency * kernel_frequency.unsqueeze(0),
            n=fft_length,
            dim=1,
        )

        return convolved[:, :length, :]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch, sequence, channels]."
            )

        if hidden_states.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected {self.d_model} input channels, "
                f"received {hidden_states.shape[-1]}."
            )

        length = hidden_states.shape[1]

        if length <= 0 or length > self.max_length:
            raise ValueError(
                "Sequence length must be between 1 and max_length."
            )

        projected = self.input_projection(hidden_states)

        values, gate = projected.chunk(2, dim=-1)

        kernel = self.filter_generator(
            length=length,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

        filtered = self.causal_convolution(values, kernel)

        gated = filtered * torch.sigmoid(gate)

        output = self.output_projection(gated)

        return self.dropout(output)
