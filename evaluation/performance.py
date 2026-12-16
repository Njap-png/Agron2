"""Reproducible end-to-end inference performance measurements."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time
from typing import Any

import torch

from core.generation.config import GenerationConfig
from evaluation.run_metadata import build_run_metadata


def _positive_integer(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}.")
    return value


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def benchmark_inference(
    generator: Any,
    prompts: list[str] | tuple[str, ...],
    *,
    generation_config: GenerationConfig | None = None,
    warmup_runs: int = 1,
    repetitions: int = 3,
) -> dict[str, Any]:
    """Measure non-streaming, single-prompt end-to-end generation latency.

    The generator must already be loaded. This benchmark intentionally does
    not claim model-load cold-start time or time-to-first-token because the
    current generator API returns a completed response rather than a stream.
    """
    generate_text = getattr(generator, "generate_text", None)
    if not callable(generate_text):
        raise TypeError("generator must provide generate_text.")

    if not isinstance(prompts, (list, tuple)) or not prompts:
        raise ValueError("prompts must be a non-empty list or tuple.")
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("every prompt must be a non-empty string.")

    warmup_runs = _positive_integer(warmup_runs, "warmup_runs", allow_zero=True)
    repetitions = _positive_integer(repetitions, "repetitions")

    if generation_config is None:
        generation_config = GenerationConfig(max_new_tokens=16, do_sample=False)
    elif not isinstance(generation_config, GenerationConfig):
        raise TypeError("generation_config must be a GenerationConfig or None.")

    device_value = getattr(generator, "device", "cpu")
    device = torch.device(str(device_value))
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA inference benchmarks are supported.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA benchmarking requires an available CUDA device.")

    tokenizer = getattr(generator, "tokenizer", None)
    tokenizer_encode = getattr(tokenizer, "encode", None)
    prompt_token_counts = [
        len(tokenizer_encode(prompt, add_special_tokens=False))
        if callable(tokenizer_encode) else None
        for prompt in prompts
    ]

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def execute(prompt: str) -> tuple[float, int]:
        synchronize()
        started = time.perf_counter()
        result = generate_text(prompt, generation_config)
        synchronize()
        elapsed = time.perf_counter() - started
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("Generation latency must be positive and finite.")
        generated_tokens = getattr(result, "generated_tokens", None)
        if (
            isinstance(generated_tokens, bool)
            or not isinstance(generated_tokens, int)
            or generated_tokens < 0
        ):
            raise TypeError(
                "generate_text must return a result with non-negative integer "
                "generated_tokens."
            )
        return elapsed, generated_tokens

    for _ in range(warmup_runs):
        for prompt in prompts:
            execute(prompt)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    latencies: list[float] = []
    generated_token_total = 0
    prompt_results = []

    for prompt_index, prompt in enumerate(prompts):
        prompt_latencies = []
        prompt_tokens_generated = 0
        for _ in range(repetitions):
            elapsed, generated = execute(prompt)
            prompt_latencies.append(elapsed)
            prompt_tokens_generated += generated
            latencies.append(elapsed)
        generated_token_total += prompt_tokens_generated
        prompt_results.append({
            "prompt_index": prompt_index,
            "prompt_tokens": prompt_token_counts[prompt_index],
            "repetitions": repetitions,
            "generated_tokens_total": prompt_tokens_generated,
            "latency_seconds": prompt_latencies,
            "median_latency_seconds": statistics.median(prompt_latencies),
        })

    total_elapsed = sum(latencies)
    peak_memory = (
        torch.cuda.max_memory_allocated(device)
        if device.type == "cuda" else None
    )

    return {
        "schema_version": 1,
        "benchmark": "agron2_inference_latency",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "measurement_scope": "loaded_generator_single_prompt_non_streaming",
        "warmup_runs_per_prompt": warmup_runs,
        "repetitions_per_prompt": repetitions,
        "prompt_count": len(prompts),
        "total_measurements": len(latencies),
        "summary": {
            "mean_latency_seconds": statistics.fmean(latencies),
            "median_latency_seconds": statistics.median(latencies),
            "p95_latency_seconds": _percentile(latencies, 0.95),
            "total_generated_tokens": generated_token_total,
            "aggregate_tokens_per_second": (
                generated_token_total / total_elapsed if total_elapsed else 0.0
            ),
            "peak_cuda_memory_bytes": peak_memory,
        },
        "unavailable_metrics": {
            "model_load_cold_start": "Generator is supplied already loaded.",
            "time_to_first_token": "The current generation API is non-streaming.",
            "cpu_tensor_peak_memory": "No reliable portable PyTorch CPU peak counter is exposed.",
        },
        "generation_config": {
            key: value
            for key, value in vars(generation_config).items()
        },
        "run_metadata": build_run_metadata(
            generator,
            generation_config=generation_config,
        ),
        "environment": {
            "python": __import__("platform").python_version(),
            "torch": torch.__version__,
            "device": str(device),
        },
        "prompts": prompt_results,
    }


def save_benchmark_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Atomically persist a JSON inference benchmark report."""
    if not isinstance(report, dict):
        raise TypeError("report must be a dictionary.")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(report, temporary, indent=2, ensure_ascii=False, allow_nan=False)
            temporary.write("\n")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


__all__ = ["benchmark_inference", "save_benchmark_report"]
