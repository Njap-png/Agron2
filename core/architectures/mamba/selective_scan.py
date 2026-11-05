import torch
from torch import nn
import torch.nn.functional as F


def selective_scan(
    inputs: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
) -> torch.Tensor:
    """
    Input-dependent selective state-space scan.

    Args:
        inputs: [batch, sequence, inner_dimension]
        delta:  [batch, sequence, inner_dimension]
        A:      [inner_dimension, state_dimension]
        B:      [batch, sequence, state_dimension]
        C:      [batch, sequence, state_dimension]
        D:      [inner_dimension]

    Returns:
        Tensor shaped [batch, sequence, inner_dimension].

    This is a reference PyTorch implementation, not an
    optimized CUDA selective scan kernel.
    """

    if inputs.ndim != 3:
        raise ValueError(
            "inputs must have shape [batch, sequence, inner_dimension]."
        )

    if delta.shape != inputs.shape:
        raise ValueError(
            "delta must have the same shape as inputs."
        )

    batch, sequence, inner_dimension = inputs.shape

    if sequence == 0:
        raise ValueError("Sequence cannot be empty.")

    if A.ndim != 2 or A.shape[0] != inner_dimension:
        raise ValueError(
            "A must have shape [inner_dimension, state_dimension]."
        )

    state_dimension = A.shape[1]

    if state_dimension <= 0:
        raise ValueError("State dimension must be positive.")

    expected_state_shape = (
        batch,
        sequence,
        state_dimension,
    )

    if B.shape != expected_state_shape:
        raise ValueError(
            "B must have shape [batch, sequence, state_dimension]."
        )

    if C.shape != expected_state_shape:
        raise ValueError(
            "C must have shape [batch, sequence, state_dimension]."
        )

    if D.shape != (inner_dimension,):
        raise ValueError(
            "D must have shape [inner_dimension]."
        )

    tensors = (delta, A, B, C, D)

    if any(
        tensor.device != inputs.device
        for tensor in tensors
    ):
        raise ValueError("All scan tensors must use the same device.")

    if not all(
        torch.is_floating_point(tensor)
        for tensor in (inputs, delta, A, B, C, D)
    ):
        raise ValueError("All scan inputs must be floating-point tensors.")

    # Use float32 for state calculations.
    u = inputs.float()
    dt = F.softplus(delta.float())
    a = A.float()
    b = B.float()
    c = C.float()
    skip = D.float()

    # Continuous-time state transition.
    # A is expected to contain negative values.
    decay = torch.exp(
        dt.unsqueeze(-1) * a.unsqueeze(0).unsqueeze(0)
    )

    # Input-dependent state injection.
    input_effect = (
        dt.unsqueeze(-1)
        * b.unsqueeze(2)
        * u.unsqueeze(-1)
    )

    state = torch.zeros(
        batch,
        inner_dimension,
        state_dimension,
        device=inputs.device,
        dtype=torch.float32,
    )

    outputs = []

    for position in range(sequence):
        state = (
            decay[:, position] * state
            + input_effect[:, position]
        )

        output = (
            state * c[:, position].unsqueeze(1)
        ).sum(dim=-1)

        outputs.append(output)

    scanned = torch.stack(outputs, dim=1)

    # Direct skip connection.
    result = scanned + u * skip.view(1, 1, -1)

    return result.to(inputs.dtype)


class SelectiveStateSpace(nn.Module):
    """Learnable input-dependent state-space parameters."""

    def __init__(
        self,
        inner_dimension: int,
        state_dimension: int,
        dt_rank: int,
    ):
        super().__init__()

        if min(
            inner_dimension,
            state_dimension,
            dt_rank,
        ) <= 0:
            raise ValueError("All dimensions must be positive.")

        self.inner_dimension = inner_dimension
        self.state_dimension = state_dimension
        self.dt_rank = dt_rank

        self.dt_projection = nn.Linear(
            inner_dimension,
            dt_rank,
            bias=False,
        )

        self.dt_output = nn.Linear(
            dt_rank,
            inner_dimension,
            bias=True,
        )

        self.B_projection = nn.Linear(
            inner_dimension,
            state_dimension,
            bias=False,
        )

        self.C_projection = nn.Linear(
            inner_dimension,
            state_dimension,
            bias=False,
        )

        # Initialize stable negative continuous-time eigenvalues.
        state_values = torch.arange(
            1,
            state_dimension + 1,
            dtype=torch.float32,
        )

        self.A_log = nn.Parameter(
            torch.log(state_values).unsqueeze(0).expand(
                inner_dimension,
                -1,
            ).clone()
        )

        self.D = nn.Parameter(
            torch.ones(inner_dimension)
        )

        nn.init.uniform_(
            self.dt_output.bias,
            -3.0,
            -1.0,
        )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:

        dt_features = self.dt_projection(inputs)

        delta = self.dt_output(dt_features)

        B = self.B_projection(inputs)
        C = self.C_projection(inputs)

        # Negative eigenvalues support stable state decay.
        A = -torch.exp(self.A_log.float())

        return selective_scan(
            inputs=inputs,
            delta=delta,
            A=A,
            B=B,
            C=C,
            D=self.D,
        )
