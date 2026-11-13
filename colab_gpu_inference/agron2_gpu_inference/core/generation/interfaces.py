from dataclasses import dataclass

import torch


@dataclass
class GenerationResult:
    """Structured result returned by the text generation engine."""

    sequences: torch.Tensor
    generated_lengths: torch.Tensor
    finished: torch.Tensor
    sequence_scores: torch.Tensor | None = None

    @property
    def num_generated_tokens(self) -> int:
        """Return the total number of newly generated tokens."""
        return int(self.generated_lengths.sum().item())
