"""Token selection and sampling utilities for Agron generation."""

from __future__ import annotations

import math

import torch


def _validate_logits(logits: torch.Tensor) -> None:
    """Validate a batch of next-token logits."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor.")
    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, vocabulary].")
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError("logits must have a non-empty batch and vocabulary.")
    if not logits.is_floating_point():
        raise TypeError("logits must have a floating-point dtype.")
    if torch.isnan(logits).any() or torch.isposinf(logits).any():
        raise ValueError("logits cannot contain NaN or positive infinity.")
    if torch.isneginf(logits).all(dim=-1).any():
        raise ValueError("Every batch row must contain at least one valid token.")


def greedy_select(logits: torch.Tensor) -> torch.Tensor:
    """Select the highest-scoring token for each batch row."""
    _validate_logits(logits)
    return torch.argmax(logits, dim=-1)


def apply_temperature(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Scale logits by a strictly positive temperature."""
    _validate_logits(logits)

    if isinstance(temperature, bool) or not isinstance(
        temperature, (int, float)
    ):
        raise TypeError("temperature must be a number.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero.")

    return logits / temperature


def top_k_filter(
    logits: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Keep only the top-k logits in each batch row."""
    _validate_logits(logits)

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer.")
    if top_k < 0:
        raise ValueError("top_k cannot be negative.")
    if top_k == 0 or top_k >= logits.shape[-1]:
        return logits.clone()

    threshold = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def top_p_filter(
    logits: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    """Keep the smallest high-probability token set reaching top_p."""
    _validate_logits(logits)

    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
        raise TypeError("top_p must be a number.")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than zero and at most one.")

    if top_p == 1:
        return logits.clone()

    sorted_logits, sorted_indices = torch.sort(
        logits, descending=True, dim=-1
    )
    sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
    cumulative_probabilities = torch.cumsum(
        sorted_probabilities, dim=-1
    )

    remove = cumulative_probabilities > top_p
    remove[:, 1:] = remove[:, :-1].clone()
    remove[:, 0] = False

    remove_original_order = torch.zeros_like(remove).scatter(
        dim=-1,
        index=sorted_indices,
        src=remove,
    )
    return logits.masked_fill(remove_original_order, float("-inf"))


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    typical_p: float = 1.0,
    min_p: float = 0.0,
    epsilon_cutoff: float = 0.0,
    eta_cutoff: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one next token per batch row."""
    _validate_logits(logits)

    filtered = apply_temperature(logits, temperature)
    filtered = top_k_filter(filtered, top_k)
    filtered = top_p_filter(filtered, top_p)
    filtered = typical_filter(filtered, typical_p)
    filtered = min_p_filter(filtered, min_p)
    filtered = epsilon_cutoff_filter(filtered, epsilon_cutoff)
    filtered = eta_cutoff_filter(filtered, eta_cutoff)

    probabilities = torch.softmax(filtered, dim=-1)

    if (
        not torch.isfinite(probabilities).all()
        or (probabilities.sum(dim=-1) <= 0).any()
    ):
        raise ValueError("Sampling produced an invalid probability distribution.")

    return torch.multinomial(
        probabilities,
        num_samples=1,
        generator=generator,
    ).squeeze(-1)
def _validate_probability_cutoff(
    name: str,
    value: float,
    *,
    allow_zero: bool,
    allow_one: bool,
):
    """Validate a probability cutoff used by advanced sampling."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    lower_valid = value >= 0 if allow_zero else value > 0
    upper_valid = value <= 1 if allow_one else value < 1

    if not lower_valid or not upper_valid:
        left = "[" if allow_zero else "("
        right = "]" if allow_one else ")"
        raise ValueError(
            f"{name} must be in the interval {left}0, 1{right}."
        )


def typical_filter(
    logits: torch.Tensor,
    typical_p: float,
) -> torch.Tensor:
    """Keep tokens closest to the distribution's entropy in information content."""
    _validate_logits(logits)
    _validate_probability_cutoff("typical_p", typical_p, allow_zero=False, allow_one=True)

    if typical_p == 1:
        return logits.clone()

    probabilities = torch.softmax(logits, dim=-1)
    log_probabilities = torch.where(
        probabilities > 0,
        probabilities.log(),
        torch.full_like(probabilities, float("-inf")),
    )

    safe_log_probabilities = torch.where(
        probabilities > 0,
        log_probabilities,
        torch.zeros_like(log_probabilities),
    )
    entropy = -(probabilities * safe_log_probabilities).sum(
        dim=-1,
        keepdim=True,
    )

    information_content = -log_probabilities
    deviation = torch.abs(information_content - entropy)

    sorted_deviation, sorted_indices = torch.sort(
        deviation,
        dim=-1,
        descending=False,
    )
    sorted_probabilities = probabilities.gather(-1, sorted_indices)
    cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)

    remove = cumulative_probabilities > typical_p
    remove[:, 1:] = remove[:, :-1].clone()
    remove[:, 0] = False

    remove_original_order = torch.zeros_like(remove).scatter(
        dim=-1,
        index=sorted_indices,
        src=remove,
    )

    return logits.masked_fill(remove_original_order, float("-inf"))


def min_p_filter(
    logits: torch.Tensor,
    min_p: float,
) -> torch.Tensor:
    """Remove tokens whose probability is below min_p times the maximum probability."""
    _validate_logits(logits)
    _validate_probability_cutoff("min_p", min_p, allow_zero=True, allow_one=True)

    if min_p == 0:
        return logits.clone()

    probabilities = torch.softmax(logits, dim=-1)
    threshold = probabilities.max(dim=-1, keepdim=True).values * min_p

    remove = probabilities < threshold
    return logits.masked_fill(remove, float("-inf"))


def epsilon_cutoff_filter(
    logits: torch.Tensor,
    epsilon_cutoff: float,
) -> torch.Tensor:
    """Remove tokens whose probability is below a fixed epsilon threshold."""
    _validate_logits(logits)
    _validate_probability_cutoff(
        "epsilon_cutoff",
        epsilon_cutoff,
        allow_zero=True,
        allow_one=False,
    )

    if epsilon_cutoff == 0:
        return logits.clone()

    probabilities = torch.softmax(logits, dim=-1)
    remove = probabilities < epsilon_cutoff

    best_indices = probabilities.argmax(dim=-1, keepdim=True)
    remove.scatter_(-1, best_indices, False)

    return logits.masked_fill(remove, float("-inf"))


def eta_cutoff_filter(
    logits: torch.Tensor,
    eta_cutoff: float,
) -> torch.Tensor:
    """Remove low-probability tokens using an entropy-adaptive eta threshold."""
    _validate_logits(logits)
    _validate_probability_cutoff(
        "eta_cutoff",
        eta_cutoff,
        allow_zero=True,
        allow_one=False,
    )

    if eta_cutoff == 0:
        return logits.clone()

    probabilities = torch.softmax(logits, dim=-1)
    log_probabilities = torch.where(
        probabilities > 0,
        probabilities.log(),
        torch.zeros_like(probabilities),
    )

    entropy = -(probabilities * log_probabilities).sum(
        dim=-1,
        keepdim=True,
    )

    entropy_adjusted_threshold = (
        math.sqrt(eta_cutoff) * torch.exp(-entropy)
    )
    threshold = torch.minimum(
        torch.full_like(entropy_adjusted_threshold, eta_cutoff),
        entropy_adjusted_threshold,
    )

    remove = probabilities < threshold

    best_indices = probabilities.argmax(dim=-1, keepdim=True)
    remove.scatter_(-1, best_indices, False)

    return logits.masked_fill(remove, float("-inf"))
