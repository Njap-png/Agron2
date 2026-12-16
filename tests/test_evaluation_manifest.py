import json
from pathlib import Path

import torch
from torch import nn

from core.generation.config import GenerationConfig
from evaluation.english_conversation import DEFAULT_CONVERSATION_SCENARIOS
from evaluation.instruction_following import DEFAULT_INSTRUCTION_CASES
from evaluation.mathematics_reasoning import DEFAULT_MATHEMATICS_CASES
from evaluation.programming_cybersecurity import (
    DEFAULT_PROGRAMMING_CYBERSECURITY_CASES,
)
from evaluation.run_metadata import build_run_metadata


ROOT = Path(__file__).resolve().parents[1]


def test_versioned_manifest_matches_default_benchmark_case_counts():
    manifest = json.loads(
        (ROOT / "evaluation" / "benchmark_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["schema_version"] == 1
    assert manifest["benchmark_version"] == "1.0.0"

    actual_counts = {
        "english_conversation": len(DEFAULT_CONVERSATION_SCENARIOS),
        "instruction_following": len(DEFAULT_INSTRUCTION_CASES),
        "mathematics_reasoning": len(DEFAULT_MATHEMATICS_CASES),
        "programming_cybersecurity": len(DEFAULT_PROGRAMMING_CYBERSECURITY_CASES),
    }
    declared_counts = {
        item["id"]: item["case_count"] for item in manifest["benchmarks"]
    }
    assert declared_counts == actual_counts

    conversation_turns = sum(
        len(scenario.turns) for scenario in DEFAULT_CONVERSATION_SCENARIOS
    )
    conversation = next(
        item for item in manifest["benchmarks"]
        if item["id"] == "english_conversation"
    )
    assert conversation["turn_count"] == conversation_turns


def test_manifest_marks_unimplemented_capabilities_without_scoring_them():
    manifest = json.loads(
        (ROOT / "evaluation" / "benchmark_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    unavailable = {item["id"] for item in manifest["not_yet_implemented"]}
    assert unavailable == {"tool_use", "persistent_memory", "multi_agent_tasks"}


def test_run_metadata_is_reproducible_for_fixed_model_and_inputs(monkeypatch):
    class Tokenizer:
        metadata = {"name": "fixture-tokenizer", "revision": "v1"}

    class Generator:
        def __init__(self):
            self.model = nn.Linear(3, 2)
            self.model.model_config = {"d_model": 3, "vocab_size": 2}
            self.tokenizer = Tokenizer()
            self.device = "cpu"

    generator = Generator()
    config = GenerationConfig(max_new_tokens=4, do_sample=False, seed=17)
    monkeypatch.setenv("GITHUB_SHA", "fixture-revision")

    first = build_run_metadata(generator, generation_config=config)
    second = build_run_metadata(generator, generation_config=config)

    assert first["source_revision"] == "fixture-revision"
    assert first["model_fingerprint"] == second["model_fingerprint"]
    assert first["tokenizer_fingerprint"] == second["tokenizer_fingerprint"]
    assert first["model_config_fingerprint"] == second["model_config_fingerprint"]
    assert first["generation_config"]["seed"] == 17
    assert first["environment"]["torch"] == torch.__version__


def test_run_metadata_changes_when_model_weights_change():
    class Tokenizer:
        metadata = {"name": "fixture-tokenizer", "revision": "v1"}

    class Generator:
        def __init__(self):
            self.model = nn.Linear(3, 2)
            self.tokenizer = Tokenizer()

    generator = Generator()
    before = build_run_metadata(generator)
    with torch.no_grad():
        generator.model.weight.add_(1.0)
    after = build_run_metadata(generator)

    assert before["model_fingerprint"] != after["model_fingerprint"]
