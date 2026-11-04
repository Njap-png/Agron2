
import torch
from torch import nn


class TokenPositionalEmbedding(nn.Module):
    """Combines token embeddings with learned positional embeddings."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_sequence_length: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if max_sequence_length <= 0:
            raise ValueError(
                "max_sequence_length must be positive."
            )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_sequence_length = max_sequence_length

        self.token_embeddings = nn.Embedding(
            vocab_size,
            d_model,
        )

        self.position_embeddings = nn.Embedding(
            max_sequence_length,
            d_model,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Input:  [batch, sequence_length]
        Output: [batch, sequence_length, d_model]
        """

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence_length]."
            )

        sequence_length = token_ids.shape[1]

        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"maximum {self.max_sequence_length}."
            )

        if token_ids.numel() > 0:
            if token_ids.min() < 0 or token_ids.max() >= self.vocab_size:
                raise ValueError(
                    "Token IDs must be within the vocabulary range."
                )

        positions = torch.arange(
            sequence_length,
            device=token_ids.device,
        )

        token_vectors = self.token_embeddings(token_ids)
        position_vectors = self.position_embeddings(positions)

        embeddings = token_vectors + position_vectors.unsqueeze(0)

        return self.dropout(embeddings)
