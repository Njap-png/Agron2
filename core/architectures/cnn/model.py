import torch
from torch import nn

from core.interfaces import SequenceEncoderInterface
from core.architectures.transformer.normalization import RMSNorm
from core.architectures.cnn.embeddings import CNNTokenEmbedding
from core.architectures.cnn.block import CausalConvBlock


class AgronCNN(nn.Module, SequenceEncoderInterface):
    """Causal convolutional sequence encoder for Agron 2.0."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int = 4,
        kernel_size: int = 3,
        dilation_base: int = 2,
        dropout: float = 0.1,
        activation: str = "gelu",
        padding_idx: int | None = None,
    ):
        super().__init__()

        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size <= 0
        ):
            raise ValueError("vocab_size must be a positive integer.")

        if (
            isinstance(d_model, bool)
            or not isinstance(d_model, int)
            or d_model <= 0
        ):
            raise ValueError("d_model must be a positive integer.")

        if (
            isinstance(n_layers, bool)
            or not isinstance(n_layers, int)
            or n_layers <= 0
        ):
            raise ValueError("n_layers must be a positive integer.")

        if (
            isinstance(kernel_size, bool)
            or not isinstance(kernel_size, int)
            or kernel_size <= 0
        ):
            raise ValueError("kernel_size must be a positive integer.")

        if (
            isinstance(dilation_base, bool)
            or not isinstance(dilation_base, int)
            or dilation_base <= 0
        ):
            raise ValueError("dilation_base must be a positive integer.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in the range [0, 1).")

        if activation not in ("relu", "gelu", "silu"):
            raise ValueError("Unsupported activation.")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers

        self.token_embedding = CNNTokenEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            padding_idx=padding_idx,
        )

        self.layers = nn.ModuleList([
            CausalConvBlock(
                d_model=d_model,
                kernel_size=kernel_size,
                dilation=dilation_base ** index,
                dropout=dropout,
                activation=activation,
            )
            for index in range(n_layers)
        ])

        self.final_norm = RMSNorm(d_model)

    @property
    def output_dimension(self) -> int:
        return self.d_model

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a PyTorch tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence]."
            )

        if token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("Batch and sequence cannot be empty.")

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must use int32 or int64.")

        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError("Token ID is outside the vocabulary.")

        hidden_states = self.token_embedding(token_ids)

        for layer in self.layers:
            hidden_states = layer(hidden_states)

        return self.final_norm(hidden_states)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.encode(token_ids)
