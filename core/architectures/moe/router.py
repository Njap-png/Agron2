import torch
from torch import nn


class MoERouter(nn.Module):
    """Learnable token-level Top-K router for a Mixture of Experts."""

    def __init__(
        self,
        d_model: int,
        num_experts: int = 4,
        top_k: int = 2,
        use_bias: bool = False,
    ):
        super().__init__()

        if (
            isinstance(d_model, bool)
            or not isinstance(d_model, int)
            or d_model <= 0
        ):
            raise ValueError("d_model must be a positive integer.")

        if (
            isinstance(num_experts, bool)
            or not isinstance(num_experts, int)
            or num_experts <= 0
        ):
            raise ValueError("num_experts must be a positive integer.")

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= num_experts
        ):
            raise ValueError(
                "top_k must be an integer between 1 and num_experts."
            )

        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k

        self.gate = nn.Linear(
            d_model,
            num_experts,
            bias=use_bias,
        )

    def forward(self, hidden_states):
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError("hidden_states must be a PyTorch tensor.")

        if hidden_states.ndim not in (2, 3):
            raise ValueError(
                "hidden_states must have shape [tokens, d_model] "
                "or [batch, sequence, d_model]."
            )

        if hidden_states.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected final dimension {self.d_model}, "
                f"received {hidden_states.shape[-1]}."
            )

        if not hidden_states.is_floating_point():
            raise TypeError(
                "hidden_states must contain floating-point values."
            )

        router_logits = self.gate(hidden_states)

        router_probabilities = torch.softmax(
            router_logits,
            dim=-1,
        )

        selected_logits, expert_indices = torch.topk(
            router_logits,
            k=self.top_k,
            dim=-1,
        )

        selected_weights = torch.softmax(
            selected_logits,
            dim=-1,
        )

        # Construct sparse probabilities for the selected experts.
        sparse_probabilities = torch.zeros_like(
            router_probabilities
        ).scatter(
            -1,
            expert_indices,
            selected_weights,
        )

        # Straight-through estimator:
        # forward uses sparse probabilities;
        # backward follows the full probability distribution.
        routing_probabilities = (
            sparse_probabilities
            - router_probabilities.detach()
            + router_probabilities
        )

        routing_weights = routing_probabilities.gather(
            -1,
            expert_indices,
        )

        return {
            "router_logits": router_logits,
            "router_probabilities": router_probabilities,
            "expert_indices": expert_indices,
            "routing_weights": routing_weights,
        }
