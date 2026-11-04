from typing import Dict, Union

import torch
from torch import nn


class NeuralFusion(nn.Module):
    """
    Combines hidden representations from multiple neural architectures.

    Supported methods:
        learned   - trainable weighted fusion
        attention - attention across architecture representations
        both      - combines learned and attention fusion

    Input:
        Dictionary of tensors, each shaped [batch, sequence, d_model].

    Output:
        Tensor shaped [batch, sequence, d_model].
    """

    SUPPORTED_METHODS = {"learned", "attention", "both"}

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        dropout: float = 0.1,
        method: str = "learned",
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported fusion method: {method}. "
                f"Choose from {sorted(self.SUPPORTED_METHODS)}."
            )

        self.d_model = d_model
        self.method = method

        # Learns the importance of each architecture at every token.
        self.gate_scorer = nn.Linear(d_model, 1)

        # Learns relationships between architecture representations.
        self.cross_architecture_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _validate(
        self,
        representations: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if not isinstance(representations, dict):
            raise TypeError("Representations must be supplied as a dictionary.")

        if len(representations) < 2:
            raise ValueError("Fusion requires at least two architectures.")

        names = list(representations.keys())
        tensors = list(representations.values())

        if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
            raise TypeError("Every representation must be a PyTorch tensor.")

        reference_shape = tensors[0].shape

        if len(reference_shape) != 3:
            raise ValueError(
                "Representations must have shape [batch, sequence, d_model]."
            )

        if reference_shape[-1] != self.d_model:
            raise ValueError(
                f"Expected hidden dimension {self.d_model}, "
                f"received {reference_shape[-1]}."
            )

        for name, tensor in zip(names, tensors):
            if tensor.shape != reference_shape:
                raise ValueError(
                    f"Architecture '{name}' has shape {tuple(tensor.shape)}; "
                    f"expected {tuple(reference_shape)}."
                )

            if tensor.device != tensors[0].device:
                raise ValueError("All representations must be on the same device.")

            if tensor.dtype != tensors[0].dtype:
                raise ValueError("All representations must have the same dtype.")

        return torch.stack(tensors, dim=2)

    def _learned_fusion(self, stacked: torch.Tensor) -> torch.Tensor:
        # [B, T, N, D] -> [B, T, N, 1]
        scores = self.gate_scorer(stacked)

        # Normalize architecture weights for each token.
        weights = torch.softmax(scores, dim=2)

        # Weighted combination -> [B, T, D]
        return torch.sum(weights * stacked, dim=2)

    def _attention_fusion(self, stacked: torch.Tensor) -> torch.Tensor:
        batch, sequence, architectures, dimension = stacked.shape

        # Treat architectures as a sequence for each token position.
        values = stacked.reshape(
            batch * sequence,
            architectures,
            dimension,
        )

        attended, _ = self.cross_architecture_attention(
            query=values,
            key=values,
            value=values,
            need_weights=False,
        )

        # Combine the updated architecture representations.
        fused = attended.mean(dim=1)

        return fused.reshape(batch, sequence, dimension)

    def forward(
        self,
        representations: Dict[str, torch.Tensor],
    ) -> torch.Tensor:

        stacked = self._validate(representations)

        if self.method == "learned":
            fused = self._learned_fusion(stacked)

        elif self.method == "attention":
            fused = self._attention_fusion(stacked)

        else:
            learned = self._learned_fusion(stacked)
            attended = self._attention_fusion(stacked)

            fused = (learned + attended) / 2.0

        return self.output_norm(self.dropout(fused))
