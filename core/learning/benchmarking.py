"""Reusable performance benchmarking for Agron training loops."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import torch


@dataclass(frozen=True)
class TrainingBenchmarkConfig:
    """Configuration for a training performance benchmark."""

    warmup_steps: int = 2
    benchmark_steps: int = 10
    token_metric: str = "tokens"

    def __post_init__(self) -> None:
        for name in ("warmup_steps", "benchmark_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer.")
            if value < (1 if name == "benchmark_steps" else 0):
                raise ValueError(
                    f"{name} must be "
                    f"{'at least 1' if name == 'benchmark_steps' else 'non-negative'}."
                )

        if not isinstance(self.token_metric, str):
            raise TypeError("token_metric must be a string.")
        if not self.token_metric.strip():
            raise ValueError("token_metric cannot be empty.")


@dataclass(frozen=True)
class TrainingBenchmarkResult:
    """Measured training performance and throughput statistics."""

    warmup_steps: int
    measured_steps: int
    elapsed_seconds: float
    average_step_time: float
    median_step_time: float
    step_time_stddev: float
    steps_per_second: float
    total_tokens: int
    tokens_per_second: float
    average_loss: float | None
    optimizer_steps: int | None
    peak_memory_allocated_bytes: int | None
    peak_memory_reserved_bytes: int | None

    def to_dict(self) -> dict[str, int | float | None]:
        """Return benchmark results as a plain dictionary."""
        return {
            "warmup_steps": self.warmup_steps,
            "measured_steps": self.measured_steps,
            "elapsed_seconds": self.elapsed_seconds,
            "average_step_time": self.average_step_time,
            "median_step_time": self.median_step_time,
            "step_time_stddev": self.step_time_stddev,
            "steps_per_second": self.steps_per_second,
            "total_tokens": self.total_tokens,
            "tokens_per_second": self.tokens_per_second,
            "average_loss": self.average_loss,
            "optimizer_steps": self.optimizer_steps,
            "peak_memory_allocated_bytes": self.peak_memory_allocated_bytes,
            "peak_memory_reserved_bytes": self.peak_memory_reserved_bytes,
        }


def benchmark_training(
    step_fn: Callable[[object], Mapping[str, object]],
    data_loader: Iterable,
    config: TrainingBenchmarkConfig | None = None,
    *,
    device: torch.device | str | None = None,
) -> TrainingBenchmarkResult:
    """Benchmark an existing training-step function.

    The supplied function receives one batch and performs one training
    micro-batch. It must return a mapping of numerical metrics, such as
    the dictionary returned by SupervisedLearning.train_step.

    Warmup and measured calls both execute real training operations and
    can update model parameters and optimizer state.

    CPU and CUDA step timings use synchronized wall-clock measurements,
    including data-loading and Python overhead. CUDA memory peaks are
    reported when CUDA is selected. CPU memory metrics are None because
    PyTorch does not expose a reliable general peak CPU tensor-memory
    counter. Specify device="cuda" when benchmarking CUDA training.
    """

    if not callable(step_fn):
        raise TypeError("step_fn must be callable.")

    if data_loader is None or not hasattr(data_loader, "__iter__"):
        raise TypeError("data_loader must be iterable.")

    if config is None:
        config = TrainingBenchmarkConfig()
    elif not isinstance(config, TrainingBenchmarkConfig):
        raise TypeError("config must be a TrainingBenchmarkConfig or None.")

    benchmark_device = (
        torch.device(device) if device is not None else torch.device("cpu")
    )

    if benchmark_device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA benchmarking are supported.")

    if benchmark_device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA benchmarking requires an available CUDA device.")
        torch.cuda.synchronize(benchmark_device)

    iterator = iter(data_loader)

    def next_batch():
        nonlocal iterator

        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(data_loader)
            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise ValueError("data_loader produced no batches.") from exc

        return batch

    def execute_step() -> Mapping[str, object]:
        metrics = step_fn(next_batch())
        if not isinstance(metrics, Mapping):
            raise TypeError("step_fn must return a mapping of training metrics.")
        return metrics

    for _ in range(config.warmup_steps):
        execute_step()

    if benchmark_device.type == "cuda":
        torch.cuda.synchronize(benchmark_device)
        torch.cuda.reset_peak_memory_stats(benchmark_device)

    step_times: list[float] = []
    losses: list[float] = []
    total_tokens = 0
    optimizer_steps = 0
    optimizer_step_metric_found = False

    # Synchronize before timing so previous GPU work is excluded.
    if benchmark_device.type == "cuda":
        torch.cuda.synchronize(benchmark_device)

    # Measure wall-clock time so throughput includes Python and data-loading
    # overhead as well as device execution.
    start_time = time.perf_counter()

    for _ in range(config.benchmark_steps):
        step_start_time = time.perf_counter()
        metrics = execute_step()

        if benchmark_device.type == "cuda":
            torch.cuda.synchronize(benchmark_device)

        step_times.append(time.perf_counter() - step_start_time)

        if "loss" in metrics and metrics["loss"] is not None:
            loss = metrics["loss"]
            if isinstance(loss, bool) or not isinstance(loss, Real):
                raise TypeError("The loss metric must be a number.")
            loss = float(loss)
            if not math.isfinite(loss):
                raise ValueError("The loss metric must be finite.")
            losses.append(loss)

        if config.token_metric in metrics:
            tokens = metrics[config.token_metric]
            if isinstance(tokens, bool) or not isinstance(tokens, Real):
                raise TypeError("The token metric must be a non-negative number.")
            tokens = float(tokens)
            if not math.isfinite(tokens) or tokens < 0 or not tokens.is_integer():
                raise ValueError("The token metric must be a non-negative integer.")
            total_tokens += int(tokens)

        if "optimizer_step" in metrics:
            update = metrics["optimizer_step"]
            if isinstance(update, bool) or not isinstance(update, Real):
                raise TypeError("optimizer_step must be a numeric metric.")
            update = float(update)
            if not math.isfinite(update) or update < 0 or not update.is_integer():
                raise ValueError("optimizer_step must be a non-negative integer.")
            optimizer_steps += int(update)
            optimizer_step_metric_found = True

    elapsed_seconds = time.perf_counter() - start_time

    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise RuntimeError("Benchmark elapsed time must be positive and finite.")

    average_step_time = statistics.fmean(step_times)
    median_step_time = statistics.median(step_times)
    step_time_stddev = (
        statistics.stdev(step_times) if len(step_times) > 1 else 0.0
    )

    peak_allocated = None
    peak_reserved = None

    if benchmark_device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(benchmark_device)
        peak_reserved = torch.cuda.max_memory_reserved(benchmark_device)

    return TrainingBenchmarkResult(
        warmup_steps=int(config.warmup_steps),
        measured_steps=int(config.benchmark_steps),
        elapsed_seconds=elapsed_seconds,
        average_step_time=average_step_time,
        median_step_time=median_step_time,
        step_time_stddev=step_time_stddev,
        steps_per_second=config.benchmark_steps / elapsed_seconds,
        total_tokens=total_tokens,
        tokens_per_second=total_tokens / elapsed_seconds,
        average_loss=statistics.fmean(losses) if losses else None,
        optimizer_steps=optimizer_steps if optimizer_step_metric_found else None,
        peak_memory_allocated_bytes=peak_allocated,
        peak_memory_reserved_bytes=peak_reserved,
    )


__all__ = [
    "TrainingBenchmarkConfig",
    "TrainingBenchmarkResult",
    "benchmark_training",
]
