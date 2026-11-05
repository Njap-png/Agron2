import torch
from torch import nn

from core.interfaces import SequenceEncoderInterface
from core.architectures.transformer.normalization import RMSNorm
from core.architectures.moe.expert import MoEExpert
from core.architectures.moe.router import MoERouter
from core.architectures.moe.load_balancing import MoELoadBalancingLoss
from core.architectures.moe.statistics import MoEExpertStatistics


class AgronMoE(nn.Module, SequenceEncoderInterface):
    """Sparse Top-K Mixture of Experts sequence encoder."""

    architecture_name = "moe"

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int | None = None,
        dropout: float = 0.1,
        activation: str = "silu",
        use_bias: bool = True,
        padding_idx: int | None = None,
    ):
        super().__init__()

        for name, value in (
            ("vocab_size", vocab_size),
            ("d_model", d_model),
            ("num_experts", num_experts),
            ("top_k", top_k),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")

        if top_k > num_experts:
            raise ValueError("top_k cannot exceed num_experts.")

        if expert_hidden_dim is None:
            expert_hidden_dim = 4 * d_model

        if (
            isinstance(expert_hidden_dim, bool)
            or not isinstance(expert_hidden_dim, int)
            or expert_hidden_dim <= 0
        ):
            raise ValueError(
                "expert_hidden_dim must be a positive integer."
            )

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be a number in [0, 1).")

        if not isinstance(activation, str):
            raise TypeError("activation must be a string.")

        if not isinstance(use_bias, bool):
            raise TypeError("use_bias must be a boolean.")

        if padding_idx is not None:
            if (
                isinstance(padding_idx, bool)
                or not isinstance(padding_idx, int)
                or not 0 <= padding_idx < vocab_size
            ):
                raise ValueError(
                    "padding_idx must be None or a valid vocabulary index."
                )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_hidden_dim = expert_hidden_dim
        self.padding_idx = padding_idx

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx,
        )

        self.router = MoERouter(
            d_model=d_model,
            num_experts=num_experts,
            top_k=top_k,
            use_bias=use_bias,
        )

        self.experts = nn.ModuleList([
            MoEExpert(
                d_model=d_model,
                expert_hidden_dim=expert_hidden_dim,
                dropout=dropout,
                activation=activation,
                use_bias=use_bias,
            )
            for _ in range(num_experts)
        ])

        self.final_norm = RMSNorm(d_model)

        self.load_balancing_loss = MoELoadBalancingLoss()
        self.expert_statistics = MoEExpertStatistics()

    @property
    def output_dimension(self) -> int:
        return self.d_model

    def _validate_token_ids(self, token_ids):
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a PyTorch tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence]."
            )

        if token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("token_ids cannot contain empty dimensions.")

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError(
                "token_ids must contain int32 or int64 values."
            )

        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError(
                "token_ids contain an index outside the vocabulary."
            )

    def _dispatch_experts(
        self,
        hidden_states,
        expert_indices,
        routing_weights,
    ):
        """Execute only the experts selected for each token."""

        batch_size, sequence_length, hidden_dimension = (
            hidden_states.shape
        )

        flat_hidden = hidden_states.reshape(
            -1,
            hidden_dimension,
        )

        flat_indices = expert_indices.reshape(
            -1,
            self.top_k,
        )

        flat_weights = routing_weights.reshape(
            -1,
            self.top_k,
        )

        combined_output = torch.zeros_like(flat_hidden)

        for expert_index, expert in enumerate(self.experts):
            token_positions, routing_slots = torch.where(
                flat_indices == expert_index
            )

            if token_positions.numel() == 0:
                continue

            selected_hidden = flat_hidden.index_select(
                0,
                token_positions,
            )

            expert_output = expert(selected_hidden)

            selected_weights = flat_weights[
                token_positions,
                routing_slots,
            ].unsqueeze(-1)

            weighted_output = expert_output * selected_weights

            combined_output = combined_output.index_add(
                0,
                token_positions,
                weighted_output,
            )

        return combined_output.reshape(
            batch_size,
            sequence_length,
            hidden_dimension,
        )

    def forward_with_auxiliary(self, token_ids):
        """
        Return hidden states together with training and routing information.
        """

        self._validate_token_ids(token_ids)

        token_ids = token_ids.long()

        hidden_states = self.embedding(token_ids)

        routing = self.router(hidden_states)

        expert_output = self._dispatch_experts(
            hidden_states=hidden_states,
            expert_indices=routing["expert_indices"],
            routing_weights=routing["routing_weights"],
        )

        encoded = self.final_norm(expert_output)

        auxiliary_loss = self.load_balancing_loss(
            router_probabilities=routing["router_probabilities"],
            expert_indices=routing["expert_indices"],
        )

        statistics = self.expert_statistics(
            router_probabilities=routing["router_probabilities"],
            expert_indices=routing["expert_indices"],
        )

        return {
            "hidden_states": encoded,
            "auxiliary_loss": auxiliary_loss,
            "router_logits": routing["router_logits"],
            "router_probabilities": routing["router_probabilities"],
            "expert_indices": routing["expert_indices"],
            "routing_weights": routing["routing_weights"],
            "statistics": statistics,
        }

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_with_auxiliary(token_ids)["hidden_states"]

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.encode(token_ids)
