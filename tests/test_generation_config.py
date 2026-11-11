import pytest

from core.generation import GenerationConfig, GenerationResult


def test_default_configuration():
    config = GenerationConfig()

    assert config.max_new_tokens == 100
    assert config.min_new_tokens == 0
    assert config.do_sample is False
    assert config.temperature == 1.0
    assert config.top_k == 0
    assert config.top_p == 1.0
    assert config.num_beams == 1


def test_custom_configuration():
    config = GenerationConfig(
        max_new_tokens=80,
        min_new_tokens=5,
        do_sample=True,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        eos_token_id=2,
        pad_token_id=1,
        suppress_tokens=[4, 5],
        seed=42,
        context_length=512,
    )

    assert config.suppress_tokens == (4, 5)
    assert config.seed == 42
    assert config.context_length == 512


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_new_tokens": -1},
        {"max_new_tokens": 1.5},
        {"max_new_tokens": True},
        {"min_new_tokens": -1},
        {"min_new_tokens": 101},
        {"temperature": 0},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": True},
        {"top_k": -1},
        {"top_k": 1.5},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_p": float("nan")},
        {"repetition_penalty": 0},
        {"repetition_penalty": float("inf")},
        {"no_repeat_ngram_size": -1},
        {"num_beams": 0},
        {"num_beams": 1.5},
        {"num_beams": True},
        {"num_beams": 4, "do_sample": True},
        {"length_penalty": -1},
        {"length_penalty": float("nan")},
        {"eos_token_id": -1},
        {"eos_token_id": True},
        {"pad_token_id": -1},
        {"seed": -1},
        {"seed": True},
        {"context_length": 0},
        {"context_length": 1.5},
        {"suppress_tokens": [1, -2]},
        {"suppress_tokens": [1, True]},
        {"suppress_tokens": [1, 1]},
        {"suppress_tokens": "1,2"},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        GenerationConfig(**kwargs)


def test_configuration_is_immutable():
    config = GenerationConfig()

    with pytest.raises(AttributeError):
        config.max_new_tokens = 50


def test_suppressed_tokens_are_normalized_to_tuple():
    config = GenerationConfig(suppress_tokens=[3, 7])

    assert config.suppress_tokens == (3, 7)
    assert isinstance(config.suppress_tokens, tuple)


def test_generation_result():
    import torch

    result = GenerationResult(
        sequences=torch.tensor([[1, 2, 3, 4], [1, 5, 6, 7]]),
        generated_lengths=torch.tensor([2, 3]),
        finished=torch.tensor([True, False]),
    )

    assert result.sequences.shape == (2, 4)
    assert result.num_generated_tokens == 5
    assert result.sequence_scores is None


def test_public_imports():
    assert GenerationConfig is not None
    assert GenerationResult is not None
from core.generation import GenerationConfig


def test_advanced_sampling_defaults():
    config = GenerationConfig()

    assert config.typical_p == 1.0
    assert config.min_p == 0.0
    assert config.epsilon_cutoff == 0.0
    assert config.eta_cutoff == 0.0


def test_advanced_sampling_custom_configuration():
    config = GenerationConfig(
        do_sample=True,
        typical_p=0.9,
        min_p=0.05,
        epsilon_cutoff=0.01,
        eta_cutoff=0.02,
    )

    assert config.typical_p == 0.9
    assert config.min_p == 0.05
    assert config.epsilon_cutoff == 0.01
    assert config.eta_cutoff == 0.02


@pytest.mark.parametrize(
    "kwargs",
    [
        {"typical_p": 0},
        {"typical_p": -0.1},
        {"typical_p": 1.1},
        {"typical_p": float("nan")},
        {"typical_p": float("inf")},
        {"typical_p": True},
        {"typical_p": "0.9"},
        {"min_p": -0.1},
        {"min_p": 1.1},
        {"min_p": float("nan")},
        {"min_p": float("inf")},
        {"min_p": True},
        {"min_p": "0.1"},
        {"epsilon_cutoff": -0.1},
        {"epsilon_cutoff": 1},
        {"epsilon_cutoff": float("nan")},
        {"epsilon_cutoff": float("inf")},
        {"epsilon_cutoff": True},
        {"epsilon_cutoff": "0.01"},
        {"eta_cutoff": -0.1},
        {"eta_cutoff": 1},
        {"eta_cutoff": float("nan")},
        {"eta_cutoff": float("inf")},
        {"eta_cutoff": True},
        {"eta_cutoff": "0.01"},
    ],
)
def test_invalid_advanced_sampling_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        GenerationConfig(**kwargs)


def test_advanced_sampling_accepts_boundary_values():
    config = GenerationConfig(
        typical_p=1.0,
        min_p=0.0,
        epsilon_cutoff=0.0,
        eta_cutoff=0.0,
    )

    assert config.typical_p == 1.0
    assert config.min_p == 0.0
