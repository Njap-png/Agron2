
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from core.architectures.transformer.config import ModelConfig
from core.architectures.transformer.attention import CausalSelfAttention
from core.architectures.transformer.embeddings import TokenPositionalEmbedding
from core.architectures.transformer.feedforward import FeedForwardNetwork
from core.architectures.transformer.normalization import NormalizationFactory
from core.interfaces import SequenceEncoderInterface


class TransformerBlock(nn.Module):
    """One pre-normalized Transformer block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "silu",
        normalization: str = "layernorm",
        eps: float = 1e-5,
        use_bias: bool = True,
    ):
        super().__init__()

        self.attention_norm = NormalizationFactory.create(
            normalization, d_model, eps
        )

        self.attention = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_bias=use_bias,
        )

        self.feedforward_norm = NormalizationFactory.create(
            normalization, d_model, eps
        )

        self.feedforward = FeedForwardNetwork(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            use_bias=use_bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention residual connection.
        x = x + self.attention(self.attention_norm(x))

        # Feed-forward residual connection.
        x = x + self.feedforward(self.feedforward_norm(x))

        return x


class AgronTransformer(nn.Module, SequenceEncoderInterface):
    """Decoder-only Transformer language model."""

    def __init__(
        self,
        vocab_size: int = 8192,
        context_length: int = 512,
        d_model: int = 384,
        n_layers: int = 4,
        n_heads: int = 6,
        d_ff: int = 1536,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        tie_embeddings: bool = True,
        activation: str = "silu",
        normalization: str = "layernorm",
        use_bias: bool = True,
        activation_checkpointing: bool = False,
        initializer_range: float = 0.02,
    ):
        super().__init__()

        dimensions = {
            "vocab_size": vocab_size,
            "context_length": context_length,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_ff": d_ff,
        }

        for name, value in dimensions.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"Model dimension '{name}' must be a positive integer."
                )

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be a finite number in [0, 1).")
        if (
            isinstance(layer_norm_eps, bool)
            or not isinstance(layer_norm_eps, (int, float))
            or not math.isfinite(layer_norm_eps)
            or layer_norm_eps <= 0
        ):
            raise ValueError("layer_norm_eps must be a finite positive number.")
        if not isinstance(tie_embeddings, bool):
            raise TypeError("tie_embeddings must be a boolean.")
        if not isinstance(use_bias, bool):
            raise TypeError("use_bias must be a boolean.")
        if not isinstance(activation, str) or not activation.strip():
            raise ValueError("activation must be a non-empty string.")
        if not isinstance(normalization, str) or not normalization.strip():
            raise ValueError("normalization must be a non-empty string.")

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.tie_embeddings = tie_embeddings

        if (
            isinstance(initializer_range, bool)
            or not isinstance(initializer_range, (int, float))
            or not torch.isfinite(torch.tensor(float(initializer_range))).item()
            or initializer_range <= 0
        ):
            raise ValueError(
                "initializer_range must be a finite positive number."
            )

        self.initializer_range = float(initializer_range)

        if not isinstance(activation_checkpointing, bool):
            raise TypeError(
                "activation_checkpointing must be a boolean."
            )

        self.activation_checkpointing = activation_checkpointing

        self._model_config = ModelConfig(
            vocab_size=vocab_size,
            context_length=context_length,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=float(dropout),
            layer_norm_eps=float(layer_norm_eps),
            tie_embeddings=tie_embeddings,
            activation=activation.lower(),
            normalization=normalization.lower(),
            use_bias=use_bias,
            activation_checkpointing=activation_checkpointing,
            initializer_range=float(initializer_range),
        )

        self.embeddings = TokenPositionalEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_sequence_length=context_length,
            dropout=dropout,
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                activation=activation,
                normalization=normalization,
                eps=layer_norm_eps,
                use_bias=use_bias,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = NormalizationFactory.create(
            normalization,
            d_model,
            layer_norm_eps,
        )

        self.output_projection = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

        if tie_embeddings:
            self.output_projection.weight = (
                self.embeddings.token_embeddings.weight
            )

        self.apply(self._initialize_weights)

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            # The tied output projection shares the token embedding parameter;
            # initialize that shared tensor only once through nn.Embedding.
            if self.tie_embeddings and module is self.output_projection:
                return
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.initializer_range,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.initializer_range,
            )

    @property
    def model_config(self) -> dict:
        """Return a fresh copy of the immutable model configuration."""
        return self._model_config.to_dict()

    @property
    def output_dimension(self) -> int:
        """Return the hidden representation dimension."""
        return self.d_model

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return hidden representations: [batch, sequence, d_model]."""
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a PyTorch tensor.")
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence_length].")
        if token_ids.shape[0] == 0:
            raise ValueError("Input batch cannot be empty.")
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must contain integer token IDs.")
        if token_ids.shape[1] == 0:
            raise ValueError("Input sequence cannot be empty.")
        if token_ids.shape[1] > self.context_length:
            raise ValueError(f"Input exceeds context length {self.context_length}.")

        x = self.embeddings(token_ids)
        for block in self.blocks:
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                x = checkpoint(
                    block,
                    x,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                x = block(x)
        return self.final_norm(x)

    def forward(
        self,
        token_ids: torch.Tensor,
        return_hidden_states: bool = False,
    ):
        """
        Input: [batch, sequence_length]
        Default output: [batch, sequence_length, vocab_size]
        """
        hidden_states = self.encode(token_ids)
        logits = self.output_projection(hidden_states)

        if return_hidden_states:
            return logits, hidden_states

        return logits

    def count_parameters(self) -> int:
        """Count unique trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
