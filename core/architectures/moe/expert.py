from torch import nn

from core.architectures.transformer.feedforward import FeedForwardNetwork


class MoEExpert(nn.Module):
    """A feed-forward expert used by the Mixture of Experts architecture."""

    def __init__(
        self,
        d_model: int,
        expert_hidden_dim: int,
        dropout: float = 0.1,
        activation: str = "silu",
        use_bias: bool = True,
    ):
        super().__init__()

        for name, value in (
            ("d_model", d_model),
            ("expert_hidden_dim", expert_hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be a number in [0, 1).")

        self.d_model = d_model
        self.expert_hidden_dim = expert_hidden_dim

        self.network = FeedForwardNetwork(
            d_model=d_model,
            d_ff=expert_hidden_dim,
            dropout=dropout,
            activation=activation,
            use_bias=use_bias,
        )

    def forward(self, hidden_states):
        if hidden_states.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected final dimension {self.d_model}, "
                f"received {hidden_states.shape[-1]}."
            )

        return self.network(hidden_states)
