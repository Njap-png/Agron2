import json

import pytest

from core.generation.config import GenerationConfig
from evaluation.performance import benchmark_inference, save_benchmark_report


class FakeResult:
    def __init__(self, generated_tokens):
        self.generated_tokens = generated_tokens


class FakeGenerator:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def generate_text(self, prompt, config):
        self.calls.append((prompt, config))
        return FakeResult(3)


def test_inference_benchmark_records_reproducible_measurements():
    generator = FakeGenerator()
    config = GenerationConfig(max_new_tokens=4, do_sample=False, seed=11)
    report = benchmark_inference(
        generator,
        ["short prompt", "another prompt"],
        generation_config=config,
        warmup_runs=1,
        repetitions=2,
    )

    assert report["schema_version"] == 1
    assert report["measurement_scope"] == "loaded_generator_single_prompt_non_streaming"
    assert report["prompt_count"] == 2
    assert report["total_measurements"] == 4
    assert report["summary"]["total_generated_tokens"] == 12
    assert report["summary"]["aggregate_tokens_per_second"] > 0
    assert report["summary"]["median_latency_seconds"] > 0
    assert report["unavailable_metrics"]["time_to_first_token"]
    assert report["generation_config"]["seed"] == 11
    assert len(generator.calls) == 6


def test_inference_benchmark_saves_machine_readable_report(tmp_path):
    report = benchmark_inference(
        FakeGenerator(),
        ["prompt"],
        warmup_runs=0,
        repetitions=1,
    )
    path = save_benchmark_report(report, tmp_path / "nested" / "report.json")
    restored = json.loads(path.read_text(encoding="utf-8"))
    assert restored["benchmark"] == "agron2_inference_latency"
    assert restored["summary"]["total_generated_tokens"] == 3


@pytest.mark.parametrize("prompts", [[], (), ["valid", " "]])
def test_inference_benchmark_rejects_invalid_prompts(prompts):
    with pytest.raises(ValueError, match="prompt"):
        benchmark_inference(FakeGenerator(), prompts)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"warmup_runs": -1}, ValueError),
        ({"warmup_runs": True}, TypeError),
        ({"repetitions": 0}, ValueError),
        ({"repetitions": 1.5}, TypeError),
    ],
)
def test_inference_benchmark_validates_measurement_counts(kwargs, error):
    with pytest.raises(error):
        benchmark_inference(FakeGenerator(), ["prompt"], **kwargs)


def test_inference_benchmark_rejects_invalid_generator_result():
    class InvalidGenerator:
        device = "cpu"

        def generate_text(self, prompt, config):
            return "plain string without token count"

    with pytest.raises(TypeError, match="generated_tokens"):
        benchmark_inference(
            InvalidGenerator(),
            ["prompt"],
            warmup_runs=0,
            repetitions=1,
        )
