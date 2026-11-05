import math

import torch
from torch import nn


class GNNNodeEmbedding(nn.Module):
    """Convert discrete node identifiers into dense representations."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dimension: int,
        padding_idx: int | None = None,
    ):
        super().__init__()

        if (
            isinstance(num_embeddings, bool)
            or not isinstance(num_embeddings, int)
            or num_embeddings <= 0
        ):
            raise ValueError("num_embeddings must be a positive integer.")

        if (
            isinstance(embedding_dimension, bool)
            or not isinstance(embedding_dimension, int)
            or embedding_dimension <= 0
        ):
            raise ValueError(
                "embedding_dimension must be a positive integer."
            )

        if padding_idx is not None:
            if (
                isinstance(padding_idx, bool)
                or not isinstance(padding_idx, int)
            ):
                raise TypeError("padding_idx must be an integer or None.")

            if not 0 <= padding_idx < num_embeddings:
                raise ValueError(
                    "padding_idx must be within the embedding vocabulary."
                )

        self.num_embeddings = num_embeddings
        self.embedding_dimension = embedding_dimension

        self.embedding = nn.Embedding(
            num_embeddings,
            embedding_dimension,
            padding_idx=padding_idx,
        )

        self.scale = math.sqrt(embedding_dimension)

    def forward(self, node_ids: torch.Tensor) -> torch.Tensor:
        if not isinstance(node_ids, torch.Tensor):
            raise TypeError("node_ids must be a PyTorch tensor.")

        if node_ids.ndim < 1:
            raise ValueError("node_ids must have at least one dimension.")

        if node_ids.numel() == 0:
            raise ValueError("node_ids cannot be empty.")

        if node_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("node_ids must contain integer identifiers.")

        if torch.any(node_ids < 0) or torch.any(
            node_ids >= self.num_embeddings
        ):
            raise ValueError("node_ids contain identifiers outside the vocabulary.")

        return self.embedding(node_ids) * self.scale
