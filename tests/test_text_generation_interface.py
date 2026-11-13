import pytest
import torch
from torch import nn

from core.generation.config import GenerationConfig
from core.generation.text_generator import (
    AgronTextGenerator,
    TextGenerationResult,
)


class DummyTokenizer:
    vocab_size = 8
    context_length = 12
    bos_token_id = 2
    eos_token_id = 3
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens=True):
        assert add_special_tokens is False
        return [5] if text else []

    def decode(self, token_ids, *, skip_special_tokens=True):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()

        return " ".join(
            str(token_id)
            for token_id in token_ids
            if not (skip_special_tokens and token_id in {0, 2, 3})
        )


class DummyLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab_size = 8
        self.context_length = 12
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape
        logits = torch.zeros(
            batch_size,
            sequence_length,
            self.vocab_size,
            device=token_ids.device,
        )
        logits[:, :, 4] = 10.0
        return logits


@pytest.fixture
def generator():
    return AgronTextGenerator(
        model=DummyLanguageModel(),
        tokenizer=DummyTokenizer(),
        device="cpu",
    )


def test_constructor_rejects_vocabulary_mismatch():
    model = DummyLanguageModel()
    model.vocab_size = 9

    with pytest.raises(ValueError, match="vocabulary sizes"):
        AgronTextGenerator(model, DummyTokenizer(), device="cpu")


def test_constructor_rejects_context_length_mismatch():
    model = DummyLanguageModel()
    model.context_length = 10

    with pytest.raises(ValueError, match="context lengths"):
        AgronTextGenerator(model, DummyTokenizer(), device="cpu")


def test_generate_text_returns_readable_continuation(generator):
    result = generator.generate_text(
        "hello",
        GenerationConfig(max_new_tokens=2),
    )

    assert isinstance(result, TextGenerationResult)
    assert result.text == "4 4"
    assert result.full_text == "5 4 4"
    assert result.token_ids.tolist() == [[2, 5, 4, 4]]
    assert result.generated_tokens == 2
    assert result.finished == [False]


def test_prompt_starts_with_bos_and_does_not_end_with_eos(generator):
    result = generator.generate_text(
        "hello",
        GenerationConfig(max_new_tokens=1),
    )

    assert result.token_ids[0, 0].item() == generator.tokenizer.bos_token_id
    assert result.token_ids[0, 1].item() == 5
    assert result.token_ids[0, -1].item() != generator.tokenizer.eos_token_id


def test_empty_prompt_is_supported(generator):
    result = generator.generate_text(
        "",
        GenerationConfig(max_new_tokens=1),
    )

    assert result.token_ids.tolist() == [[2, 4]]
    assert result.text == "4"


def test_zero_new_tokens_returns_empty_continuation(generator):
    result = generator.generate_text(
        "hello",
        GenerationConfig(max_new_tokens=0),
    )

    assert result.text == ""
    assert result.full_text == "5"
    assert result.generated_tokens == 0


def test_generate_text_rejects_non_string_prompt(generator):
    with pytest.raises(TypeError, match="prompt must be a string"):
        generator.generate_text(123)


def test_generate_text_rejects_invalid_config(generator):
    with pytest.raises(TypeError, match="GenerationConfig"):
        generator.generate_text("hello", config={})


def test_generate_text_rejects_prompt_over_context_length(generator):
    class LongTokenizer(DummyTokenizer):
        def encode(self, text, *, add_special_tokens=True):
            return [5] * self.context_length

    long_generator = AgronTextGenerator(
        DummyLanguageModel(),
        LongTokenizer(),
        device="cpu",
    )

    with pytest.raises(ValueError, match="context length"):
        long_generator.generate_text("long prompt")


def test_generation_preserves_model_training_state(generator):
    generator.model.train()
    generator.generate_text(
        "hello",
        GenerationConfig(max_new_tokens=1),
    )

    assert generator.model.training is True


def test_generation_respects_model_evaluation_state(generator):
    generator.model.eval()
    generator.generate_text(
        "hello",
        GenerationConfig(max_new_tokens=1),
    )

    assert generator.model.training is False


def test_cuda_request_is_rejected_when_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA was requested"):
        AgronTextGenerator(
            DummyLanguageModel(),
            DummyTokenizer(),
            device="cuda",
        )
