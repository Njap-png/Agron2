import torch
from torch import nn
import torch.nn.functional as F


class DiagonalStateSpace(nn.Module):
    """Learnable diagonal continuous-time state-space dynamics."""

    def __init__(
        self,
        d_model: int,
        state_dimension: int,
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if state_dimension <= 0:
            raise ValueError("state_dimension must be positive.")

        self.d_model = d_model
        self.state_dimension = state_dimension

        initial_values = torch.arange(
            1,
            state_dimension + 1,
            dtype=torch.float32,
        )

        self.A_log = nn.Parameter(
            torch.log(initial_values)
            .unsqueeze(0)
            .expand(d_model, -1)
            .clone()
        )

        self.B = nn.Parameter(
            torch.randn(d_model, state_dimension) * 0.02
        )

        self.C = nn.Parameter(
            torch.randn(d_model, state_dimension) * 0.02
        )

        self.D = nn.Parameter(torch.ones(d_model))

        self.log_step = nn.Parameter(
            torch.full((d_model,), -2.0)
        )

    def discrete_parameters(self):
        """Convert continuous dynamics into stable discrete parameters."""

        A = -torch.exp(self.A_log.float())

        step = F.softplus(self.log_step.float()).unsqueeze(-1)

        A_bar = torch.exp(step * A)

        B_bar = (
            (A_bar - 1.0)
            / A.clamp(max=-1e-6)
        ) * self.B.float()

        return A_bar, B_bar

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

        A_bar, B_bar = self.discrete_parameters()

        u = inputs.float()

        state = torch.zeros(
            inputs.shape[0],
            self.d_model,
            self.state_dimension,
            device=inputs.device,
            dtype=torch.float32,
        )

        outputs = []

        C = self.C.float()
        D = self.D.float()

        for position in range(inputs.shape[1]):
            current_input = u[:, position].unsqueeze(-1)

            state = (
                A_bar.unsqueeze(0) * state
                + B_bar.unsqueeze(0) * current_input
            )

            output = (
                state * C.unsqueeze(0)
            ).sum(dim=-1)

            output = output + D.unsqueeze(0) * u[:, position]

            outputs.append(output)

        result = torch.stack(outputs, dim=1)

        return result.to(inputs.dtype)
