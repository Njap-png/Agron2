
from torch import nn


class FeedForwardNetwork(nn.Module):
    """Position-wise feed-forward network for a Transformer."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "silu",
        use_bias: bool = True,
    ):
        super().__init__()

        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive.")

        activation_functions = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
        }

        activation = activation.lower()

        if activation not in activation_functions:
            raise ValueError(
                f"Unsupported activation: {activation}. "
                f"Choose from {list(activation_functions)}."
            )

        self.network = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=use_bias),
            activation_functions[activation](),
            nn.Linear(d_ff, d_model, bias=use_bias),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.network(x)
