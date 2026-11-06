import torch
from torch import nn

from core.architectures.s4.state_space import DiagonalStateSpace


class S4Convolution(nn.Module):
    """Generate and apply a causal state-space convolution kernel."""

    def __init__(
        self,
        d_model: int,
        state_dimension: int,
    ):
        super().__init__()

        if d_model <= 0 or state_dimension <= 0:
            raise ValueError("Dimensions must be positive.")

        self.d_model = d_model
        self.state_dimension = state_dimension

        self.state_space = DiagonalStateSpace(
            d_model=d_model,
            state_dimension=state_dimension,
        )

    def generate_kernel(self, sequence_length: int) -> torch.Tensor:
        """Generate a causal convolution kernel."""

        if (
            isinstance(sequence_length, bool)
            or not isinstance(sequence_length, int)
            or sequence_length <= 0
        ):
            raise ValueError(
                "sequence_length must be a positive integer."
            )

        A_bar, B_bar = self.state_space.discrete_parameters()

        C = self.state_space.C.float()

        # Generate successive powers of A_bar using cumulative
        # multiplication. This is faster than general tensor power
        # operations for the tested sequence lengths.
        if sequence_length == 1:
            transitions = torch.ones_like(A_bar).unsqueeze(-1)
        else:
            repeated = A_bar.unsqueeze(-1).expand(
                -1, -1, sequence_length - 1
            )

            factors = torch.cat(
                [
                    torch.ones_like(A_bar).unsqueeze(-1),
                    repeated,
                ],
                dim=-1,
            )

            transitions = torch.cumprod(
                factors,
                dim=-1,
            )

        # Each kernel position represents the state response
        # to an input from that many positions in the past.
        kernel = (
            C.unsqueeze(-1)
            * B_bar.unsqueeze(-1)
            * transitions
        ).sum(dim=1)

        return kernel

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

        sequence_length = inputs.shape[1]

        kernel = self.generate_kernel(sequence_length)

        # FFT multiplication performs causal convolution
        # after retaining only the first sequence_length outputs.
        fft_length = 2 * sequence_length

        signal = inputs.float().transpose(1, 2)

        signal_fft = torch.fft.rfft(
            signal,
            n=fft_length,
            dim=-1,
        )

        kernel_fft = torch.fft.rfft(
            kernel,
            n=fft_length,
            dim=-1,
        )

        result_fft = signal_fft * kernel_fft.unsqueeze(0)

        result = torch.fft.irfft(
            result_fft,
            n=fft_length,
            dim=-1,
        )

        result = result[..., :sequence_length]

        # Direct feedthrough term.
        result = result + signal * self.state_space.D.float().view(
            1, -1, 1
        )

        result = result.transpose(1, 2)

        return result.to(inputs.dtype)
