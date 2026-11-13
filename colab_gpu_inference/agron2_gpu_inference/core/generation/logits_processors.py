from collections.abc import Sequence

import torch


class LogitsProcessor:
    """Base interface for generation-time logits processors."""

    def __call__(
        self,
        input_ids: torch.Tensor,
        scores: torch.Tensor,
        generated_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class RepetitionPenaltyProcessor(LogitsProcessor):
    """Apply a penalty to tokens that already occur in each sequence."""

    def __init__(self, penalty: float):
        if isinstance(penalty, bool) or not isinstance(penalty, (int, float)):
            raise ValueError("penalty must be a positive finite number.")

        import math
        if not math.isfinite(penalty) or penalty <= 0:
            raise ValueError("penalty must be a positive finite number.")

        self.penalty = float(penalty)

    def __call__(self, input_ids, scores, generated_lengths=None):
        _validate_inputs(input_ids, scores)

        if self.penalty == 1.0:
            return scores

        result = scores.clone()

        for batch_index in range(input_ids.shape[0]):
            token_ids = torch.unique(input_ids[batch_index])
            token_scores = result[batch_index, token_ids]

            result[batch_index, token_ids] = torch.where(
                token_scores < 0,
                token_scores * self.penalty,
                token_scores / self.penalty,
            )

        return result


class NoRepeatNGramProcessor(LogitsProcessor):
    """Prevent an n-gram from repeating within a sequence."""

    def __init__(self, ngram_size: int):
        if (
            isinstance(ngram_size, bool)
            or not isinstance(ngram_size, int)
            or ngram_size < 0
        ):
            raise ValueError("ngram_size must be a non-negative integer.")

        self.ngram_size = ngram_size

    def __call__(self, input_ids, scores, generated_lengths=None):
        _validate_inputs(input_ids, scores)

        if self.ngram_size <= 1:
            return scores

        result = scores.clone()
        n = self.ngram_size

        for batch_index in range(input_ids.shape[0]):
            tokens = input_ids[batch_index].tolist()

            if len(tokens) < n - 1:
                continue

            prefix = tuple(tokens[-(n - 1):])
            banned_tokens = set()

            for index in range(len(tokens) - n + 1):
                ngram = tokens[index:index + n]

                if tuple(ngram[:-1]) == prefix:
                    banned_tokens.add(ngram[-1])

            if banned_tokens:
                banned_ids = torch.tensor(
                    sorted(banned_tokens),
                    dtype=torch.long,
                    device=scores.device,
                )
                result[batch_index, banned_ids] = -torch.inf

        return result


class SuppressTokensProcessor(LogitsProcessor):
    """Prevent selected token IDs from being generated."""

    def __init__(self, token_ids: Sequence[int]):
        if not isinstance(token_ids, (tuple, list)):
            raise ValueError("token_ids must be a tuple or list.")

        normalized = tuple(token_ids)

        if any(
            isinstance(token, bool)
            or not isinstance(token, int)
            or token < 0
            for token in normalized
        ):
            raise ValueError("Token IDs must be non-negative integers.")

        if len(set(normalized)) != len(normalized):
            raise ValueError("Token IDs cannot contain duplicates.")

        self.token_ids = normalized

    def __call__(self, input_ids, scores, generated_lengths=None):
        _validate_inputs(input_ids, scores)

        if not self.token_ids:
            return scores

        if any(token >= scores.shape[-1] for token in self.token_ids):
            raise ValueError("A suppressed token ID exceeds the vocabulary.")

        result = scores.clone()
        result[:, list(self.token_ids)] = -torch.inf
        return result


class MinLengthProcessor(LogitsProcessor):
    """Suppress EOS until every applicable sequence reaches minimum length."""

    def __init__(self, eos_token_id: int | None, min_new_tokens: int):
        if eos_token_id is not None and (
            isinstance(eos_token_id, bool)
            or not isinstance(eos_token_id, int)
            or eos_token_id < 0
        ):
            raise ValueError("eos_token_id must be a non-negative integer or None.")

        if (
            isinstance(min_new_tokens, bool)
            or not isinstance(min_new_tokens, int)
            or min_new_tokens < 0
        ):
            raise ValueError("min_new_tokens must be a non-negative integer.")

        self.eos_token_id = eos_token_id
        self.min_new_tokens = min_new_tokens

    def __call__(self, input_ids, scores, generated_lengths=None):
        _validate_inputs(input_ids, scores)

        if self.eos_token_id is None or self.min_new_tokens == 0:
            return scores

        if self.eos_token_id >= scores.shape[-1]:
            raise ValueError("EOS token ID exceeds the vocabulary.")

        if generated_lengths is None:
            raise ValueError("generated_lengths is required.")

        if (
            not isinstance(generated_lengths, torch.Tensor)
            or generated_lengths.ndim != 1
            or generated_lengths.shape[0] != scores.shape[0]
        ):
            raise ValueError(
                "generated_lengths must have shape [batch_size]."
            )

        result = scores.clone()
        unfinished = generated_lengths < self.min_new_tokens
        result[unfinished, self.eos_token_id] = -torch.inf
        return result


def _validate_inputs(input_ids, scores):
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a PyTorch tensor.")

    if not isinstance(scores, torch.Tensor):
        raise TypeError("scores must be a PyTorch tensor.")

    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence].")

    if scores.ndim != 2:
        raise ValueError("scores must have shape [batch, vocabulary].")

    if input_ids.shape[0] != scores.shape[0]:
        raise ValueError("Input and score batch sizes must match.")

    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must contain integer token IDs.")

    if scores.shape[1] == 0:
        raise ValueError("Vocabulary dimension cannot be empty.")

    if input_ids.numel() and (
        torch.any(input_ids < 0) or torch.any(input_ids >= scores.shape[1])
    ):
        raise ValueError("input_ids contain token IDs outside the vocabulary.")
