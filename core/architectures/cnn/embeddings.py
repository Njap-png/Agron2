import torch
from torch import nn


class CNNTokenEmbedding(nn.Module):
    """Token embeddings for the Agron CNN architecture."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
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

        if padding_idx is not None:
            if (
                isinstance(padding_idx, bool)
                or not isinstance(padding_idx, int)
                or not 0 <= padding_idx < vocab_size
            ):
                raise ValueError(
                    "padding_idx must be within the vocabulary."
                )

        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx,
        )

        self.scale = d_model ** 0.5

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a PyTorch tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence]."
            )

        if token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("Input batch and sequence cannot be empty.")

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must use int32 or int64.")

        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError("Token ID is outside the vocabulary.")

        return self.embedding(token_ids.long()) * self.scale
