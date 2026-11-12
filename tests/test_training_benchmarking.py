import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from core.learning.benchmarking import (
    TrainingBenchmarkConfig,
    TrainingBenchmarkResult,
    benchmark_training,
)
from core.learning.supervised import SupervisedLearning


class TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size=16, hidden_size=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        return self.output(self.embedding(input_ids))


@pytest.fixture
def model():
    torch.manual_seed(42)
    return TinyLanguageModel()


@pytest.fixture
def loader():
    inputs = torch.randint(0, 16, (4, 5))
    labels = inputs.clone()
    return DataLoader(
        TensorDataset(inputs, labels),
        batch_size=2,
        shuffle=False,
    )


def make_supervised_step(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    algorithm = SupervisedLearning()

    def step(batch):
        input_ids, labels = batch
        return algorithm.train_step(
            model,
            {"input_ids": input_ids, "labels": labels},
            optimizer,
        )

    return step


def test_benchmark_returns_result(model, loader):
    result = benchmark_training(
        make_supervised_step(model),
        loader,
        TrainingBenchmarkConfig(warmup_steps=1, benchmark_steps=3),
    )

    assert isinstance(result, TrainingBenchmarkResult)
    assert result.warmup_steps == 1
    assert result.measured_steps == 3
    assert result.elapsed_seconds > 0
    assert result.average_step_time > 0
    assert result.median_step_time > 0
    assert result.step_time_stddev >= 0
    assert result.steps_per_second > 0
    assert result.total_tokens == 24
    assert result.tokens_per_second > 0
    assert result.average_loss is not None
    assert math.isfinite(result.average_loss)
    assert result.optimizer_steps == 3
    assert result.peak_memory_allocated_bytes is None
    assert result.peak_memory_reserved_bytes is None


def test_warmup_steps_are_excluded_from_measurement(loader):
    calls = []

    def step(batch):
        calls.append(1)
        return {"loss": 1.0, "tokens": 4, "optimizer_step": 1.0}

    result = benchmark_training(
        step,
        loader,
        TrainingBenchmarkConfig(warmup_steps=2, benchmark_steps=3),
    )

    assert len(calls) == 5
    assert result.measured_steps == 3
    assert result.total_tokens == 12
    assert result.optimizer_steps == 3
    assert result.average_loss == 1.0


def test_training_benchmark_updates_model(model, loader):
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    benchmark_training(
        make_supervised_step(model),
        loader,
        TrainingBenchmarkConfig(warmup_steps=0, benchmark_steps=2),
    )

    assert any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )


def test_loader_restarts_when_benchmark_needs_more_batches(loader):
    calls = []

    def step(batch):
        calls.append(1)
        return {"tokens": 1}

    result = benchmark_training(
        step,
        loader,
        TrainingBenchmarkConfig(warmup_steps=0, benchmark_steps=5),
    )

    assert len(calls) == 5
    assert result.total_tokens == 5


def test_result_can_be_converted_to_dictionary(model, loader):
    result = benchmark_training(
        make_supervised_step(model),
        loader,
        TrainingBenchmarkConfig(warmup_steps=0, benchmark_steps=1),
    )

    values = result.to_dict()

    assert isinstance(values, dict)
    assert values["measured_steps"] == 1
    assert values["steps_per_second"] > 0


def test_missing_optional_metrics_are_none(loader):
    result = benchmark_training(
        lambda batch: {},
        loader,
        TrainingBenchmarkConfig(warmup_steps=0, benchmark_steps=2),
    )

    assert result.average_loss is None
    assert result.optimizer_steps is None
    assert result.total_tokens == 0
    assert result.tokens_per_second == 0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"warmup_steps": -1}, ValueError),
        ({"warmup_steps": True}, TypeError),
        ({"benchmark_steps": 0}, ValueError),
        ({"benchmark_steps": 1.5}, TypeError),
        ({"token_metric": 1}, TypeError),
        ({"token_metric": ""}, ValueError),
    ],
)
def test_invalid_config_is_rejected(kwargs, error):
    with pytest.raises(error):
        TrainingBenchmarkConfig(**kwargs)


def test_invalid_step_function_is_rejected(loader):
    with pytest.raises(TypeError, match="step_fn"):
        benchmark_training(
            None,
            loader,
            TrainingBenchmarkConfig(benchmark_steps=1),
        )


def test_invalid_loader_is_rejected():
    with pytest.raises(TypeError, match="data_loader"):
        benchmark_training(
            lambda batch: {},
            None,
            TrainingBenchmarkConfig(benchmark_steps=1),
        )


def test_invalid_config_type_is_rejected(loader):
    with pytest.raises(TypeError, match="config"):
        benchmark_training(lambda batch: {}, loader, config={})


def test_empty_loader_is_rejected():
    empty_loader = DataLoader(
        TensorDataset(torch.empty((0, 5), dtype=torch.long)),
        batch_size=2,
    )

    with pytest.raises(ValueError, match="no batches"):
        benchmark_training(
            lambda batch: {},
            empty_loader,
            TrainingBenchmarkConfig(warmup_steps=0, benchmark_steps=1),
        )


def test_non_mapping_step_result_is_rejected(loader):
    with pytest.raises(TypeError, match="mapping"):
        benchmark_training(
            lambda batch: 1.0,
            loader,
            TrainingBenchmarkConfig(warmup_steps=0, benchmark_steps=1),
        )


@pytest.mark.parametrize(
    "metrics",
    [
        {"tokens": -1},
        {"tokens": float("inf")},
        {"tokens": 1.5},
        {"loss": float("nan")},
        {"optimizer_step": -1},
    ],
)
def test_invalid_metrics_are_rejected(loader, metrics):
    with pytest.raises((TypeError, ValueError)):
        benchmark_training(
            lambda batch: metrics,
            loader,
            TrainingBenchmarkConfig(warmup_steps=0, benchmark_steps=1),
        )


def test_unavailable_cuda_is_rejected(loader):
    if torch.cuda.is_available():
        pytest.skip("CUDA is available in this environment.")

    with pytest.raises(ValueError, match="CUDA"):
        benchmark_training(
            lambda batch: {},
            loader,
            TrainingBenchmarkConfig(warmup_steps=0, benchmark_steps=1),
            device="cuda",
        )
