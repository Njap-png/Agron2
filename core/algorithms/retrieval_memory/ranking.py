"""Reusable ranking and fusion utilities for retrieval algorithms."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real

from core.algorithms.retrieval_memory.interfaces import RetrievalResult


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalResult]],
    weights: Sequence[float] | None = None,
    rrf_k: float = 60.0,
    top_k: int | None = None,
    min_score: float | None = None,
) -> tuple[RetrievalResult, ...]:
    """Merge ranked retrieval results using weighted RRF.

    Each result contributes weight / (rrf_k + rank) to its
    memory's fused score. Duplicate memories are counted once
    per ranking, and ties preserve first-seen order.
    """
    if not isinstance(rankings, (list, tuple)):
        raise TypeError("rankings must be a list or tuple.")

    def validate_positive_number(value: object, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        try:
            normalized = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{name} must be finite.") from exc

        if not math.isfinite(normalized):
            raise ValueError(f"{name} must be finite.")

        if normalized <= 0:
            raise ValueError(f"{name} must be positive.")

        return normalized

    normalized_rrf_k = validate_positive_number(rrf_k, "rrf_k")

    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer or None.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

    normalized_min_score = None

    if min_score is not None:
        if isinstance(min_score, bool) or not isinstance(min_score, Real):
            raise TypeError("min_score must be a real number.")

        try:
            normalized_min_score = float(min_score)
        except (OverflowError, ValueError) as exc:
            raise ValueError("min_score must be finite.") from exc

        if not math.isfinite(normalized_min_score):
            raise ValueError("min_score must be finite.")

    if weights is None:
        normalized_weights = (1.0,) * len(rankings)
    else:
        if not isinstance(weights, (list, tuple)):
            raise TypeError("weights must be a list, tuple, or None.")

        if len(weights) != len(rankings):
            raise ValueError("weights must match the number of rankings.")

        normalized_weights = tuple(
            validate_positive_number(weight, f"weights[{index}]")
            for index, weight in enumerate(weights)
        )

    fused: dict[str, list[object]] = {}
    insertion_order = 0

    for ranking, weight in zip(rankings, normalized_weights):
        if not isinstance(ranking, (list, tuple)):
            raise TypeError("Each ranking must be a list or tuple.")

        seen_ids = set()

        for result in ranking:
            if not isinstance(result, RetrievalResult):
                raise TypeError(
                    "Every ranking entry must be a RetrievalResult."
                )

            memory_id = result.record.memory_id

            if memory_id in seen_ids:
                raise ValueError(
                    "A ranking cannot contain duplicate memory IDs."
                )

            seen_ids.add(memory_id)

            if memory_id not in fused:
                fused[memory_id] = [
                    result.record,
                    0.0,
                    insertion_order,
                ]
                insertion_order += 1

            contribution = weight / (
                normalized_rrf_k + result.rank
            )

            fused[memory_id][1] = (
                float(fused[memory_id][1]) + contribution
            )

    ranked = []

    for record, score, order in fused.values():
        normalized_score = float(score)

        if (
            normalized_min_score is not None
            and normalized_score < normalized_min_score
        ):
            continue

        ranked.append((record, normalized_score, int(order)))

    ranked.sort(key=lambda item: (-item[1], item[2]))

    if top_k is not None:
        ranked = ranked[:top_k]

    return tuple(
        RetrievalResult(
            record=record,
            score=score,
            rank=rank,
        )
        for rank, (record, score, _) in enumerate(ranked, start=1)
    )
