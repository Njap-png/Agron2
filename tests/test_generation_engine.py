import torch
import pytest
from torch import nn

from core.interfaces import ModelOutput
from core.generation.config import GenerationConfig


class DeterministicLanguageModel(nn.Module):
    def __init__(self, vocab_size=8, context_length=8):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.anchor = nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, token_ids):
        self.calls.append(token_ids.detach().clone())
        logits = torch.full(
            (token_ids.shape[0], token_ids.shape[1], self.vocab_size),
            -10.0,
            device=token_ids.device,
        )
        next_tokens = (token_ids[:, -1] + 1) % self.vocab_size
        logits[:, -1, :].scatter_(1, next_tokens.unsqueeze(1), 10.0)
        return logits


class ModelOutputLanguageModel(DeterministicLanguageModel):
    def forward(self, token_ids):
        logits = super().forward(token_ids)
        return ModelOutput(
            logits=logits,
            hidden_states=torch.zeros(
                (*logits.shape[:2], 4),
                device=logits.device,
            ),
        )


class HiddenStateOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab_size = 8

    def forward(self, token_ids):
        return torch.zeros(
            token_ids.shape[0],
            token_ids.shape[1],
            4,
            device=token_ids.device,
        )


class TupleOutputLanguageModel(DeterministicLanguageModel):
    def forward(self, token_ids):
        logits = super().forward(token_ids)
        return (
            logits,
            torch.zeros(
                (*logits.shape[:2], 4),
                device=logits.device,
            ),
        )


def make_input(batch_size=1):
    return torch.tensor([[1, 2]] * batch_size, dtype=torch.long)


class TestBasicGeneration:
    def test_greedy_generation_produces_expected_tokens(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(),
            GenerationConfig(max_new_tokens=3),
        )

        assert result.sequences.tolist() == [[1, 2, 3, 4, 5]]
        assert result.generated_lengths.tolist() == [3]
        assert result.finished.tolist() == [False]

    def test_respects_maximum_new_tokens(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(),
            GenerationConfig(max_new_tokens=2),
        )

        assert result.sequences.shape == (1, 4)
        assert result.generated_lengths.tolist() == [2]

    def test_zero_new_tokens_returns_input_unchanged(self):
        from core.generation.engine import TextGenerator

        input_ids = make_input()
        result = TextGenerator(DeterministicLanguageModel()).generate(
            input_ids,
            GenerationConfig(max_new_tokens=0),
        )

        assert torch.equal(result.sequences, input_ids)
        assert result.generated_lengths.tolist() == [0]
        assert result.finished.tolist() == [False]

    def test_supports_model_output(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(ModelOutputLanguageModel()).generate(
            make_input(),
            GenerationConfig(max_new_tokens=2),
        )

        assert result.sequences.tolist() == [[1, 2, 3, 4]]

    def test_supports_logits_and_hidden_state_tuple(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(TupleOutputLanguageModel()).generate(
            make_input(),
            GenerationConfig(max_new_tokens=2),
        )

        assert result.sequences.tolist() == [[1, 2, 3, 4]]

    def test_rejects_hidden_state_only_output(self):
        from core.generation.engine import TextGenerator

        with pytest.raises((TypeError, ValueError), match="logits|vocabulary"):
            TextGenerator(HiddenStateOnlyModel()).generate(
                make_input(),
                GenerationConfig(max_new_tokens=1),
            )


class EOSLanguageModel(nn.Module):
    """Predicts EOS for the first sequence and another token for the second."""

    def __init__(self, eos_token_id=7):
        super().__init__()
        self.eos_token_id = eos_token_id
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, token_ids):
        batch_size = token_ids.shape[0]
        sequence_length = token_ids.shape[1]
        logits = torch.full(
            (batch_size, sequence_length, 8),
            -10.0,
            device=token_ids.device,
        )

        for row in range(batch_size):
            if token_ids[row, 0].item() == 1:
                next_token = self.eos_token_id
            else:
                next_token = (token_ids[row, -1].item() + 1) % 8

            logits[row, -1, next_token] = 10.0

        return logits


class TestEOSAndBatchGeneration:
    def test_stops_when_eos_is_generated(self):
        from core.generation.engine import TextGenerator

        model = EOSLanguageModel()
        result = TextGenerator(model).generate(
            make_input(),
            GenerationConfig(max_new_tokens=5, eos_token_id=7),
        )

        assert result.sequences.tolist() == [[1, 2, 7]]
        assert result.generated_lengths.tolist() == [1]
        assert result.finished.tolist() == [True]

    def test_batch_members_finish_independently(self):
        from core.generation.engine import TextGenerator

        model = EOSLanguageModel()
        input_ids = torch.tensor([[1, 2], [2, 3]], dtype=torch.long)
        result = TextGenerator(model).generate(
            input_ids,
            GenerationConfig(
                max_new_tokens=3,
                eos_token_id=7,
                pad_token_id=0,
            ),
        )

        assert result.sequences.shape == (2, 5)
        assert result.generated_lengths.tolist() == [1, 3]
        assert result.finished.tolist() == [True, False]
        assert result.sequences[0, 2].item() == 7
        assert result.sequences[0, 3:].tolist() == [0, 0]

    def test_minimum_length_prevents_early_eos(self):
        from core.generation.engine import TextGenerator

        model = EOSLanguageModel()
        result = TextGenerator(model).generate(
            make_input(),
            GenerationConfig(
                max_new_tokens=4,
                min_new_tokens=2,
                eos_token_id=7,
            ),
        )

        assert result.generated_lengths.tolist() == [3]
        assert result.finished.tolist() == [True]
        assert result.sequences[0, 2].item() != 7
        assert result.sequences[0, 3].item() != 7
        assert result.sequences[0, 4].item() == 7


class TestContextWindow:
    def test_model_input_is_truncated_to_context_length(self):
        from core.generation.engine import TextGenerator

        model = DeterministicLanguageModel(context_length=3)
        input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        result = TextGenerator(model).generate(
            input_ids,
            GenerationConfig(max_new_tokens=2),
        )

        assert result.sequences.tolist() == [[1, 2, 3, 4, 5, 6]]
        assert all(call.shape[1] <= 3 for call in model.calls)
        assert model.calls[-1].tolist() == [[3, 4, 5]]

    def test_config_context_length_overrides_model_context_length(self):
        from core.generation.engine import TextGenerator

        model = DeterministicLanguageModel(context_length=6)
        input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        TextGenerator(model).generate(
            input_ids,
            GenerationConfig(max_new_tokens=1, context_length=2),
        )

        assert model.calls[-1].shape[1] == 2

    def test_unlimited_context_when_no_limit_is_available(self):
        from core.generation.engine import TextGenerator

        model = DeterministicLanguageModel()
        del model.context_length
        input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        TextGenerator(model).generate(
            input_ids,
            GenerationConfig(max_new_tokens=1),
        )

        assert model.calls[-1].shape[1] == 5


class TestSamplingGeneration:
    def test_sampling_uses_configured_random_seed(self):
        from core.generation.engine import TextGenerator

        config = GenerationConfig(
            max_new_tokens=5,
            do_sample=True,
            seed=1234,
        )

        first = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(), config
        )
        second = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(), config
        )

        assert torch.equal(first.sequences, second.sequences)

    def test_sampling_respects_temperature_and_top_k(self):
        from core.generation.engine import TextGenerator

        model = DeterministicLanguageModel()
        result = TextGenerator(model).generate(
            make_input(),
            GenerationConfig(
                max_new_tokens=3,
                do_sample=True,
                temperature=0.8,
                top_k=1,
                seed=42,
            ),
        )

        assert result.generated_lengths.tolist() == [3]
        assert result.sequences.shape == (1, 5)

    def test_sampling_respects_top_p(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(),
            GenerationConfig(
                max_new_tokens=3,
                do_sample=True,
                top_p=0.9,
                seed=42,
            ),
        )

        assert result.generated_lengths.tolist() == [3]
        assert result.sequences.shape == (1, 5)

    def test_greedy_mode_is_used_when_sampling_is_disabled(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(),
            GenerationConfig(
                max_new_tokens=3,
                do_sample=False,
                temperature=0.5,
                top_k=1,
            ),
        )

        assert result.sequences.tolist() == [[1, 2, 3, 4, 5]]


class TestGenerationLogitsControls:
    def test_repetition_penalty_changes_repeated_token_preference(self):
        from core.generation.engine import TextGenerator

        class RepetitionModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def forward(self, token_ids):
                logits = torch.zeros(
                    token_ids.shape[0],
                    token_ids.shape[1],
                    8,
                    device=token_ids.device,
                )
                logits[:, -1, 3] = 2.0
                logits[:, -1, 4] = 1.5
                return logits

        result = TextGenerator(RepetitionModel()).generate(
            torch.tensor([[3]], dtype=torch.long),
            GenerationConfig(
                max_new_tokens=1,
                repetition_penalty=2.0,
            ),
        )

        assert result.sequences[0, -1].item() == 4

    def test_suppressed_token_is_never_generated(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(),
            GenerationConfig(
                max_new_tokens=1,
                suppress_tokens=(3,),
            ),
        )

        assert result.sequences[0, -1].item() != 3

    def test_no_repeat_bigram_prevents_repeated_bigram(self):
        from core.generation.engine import TextGenerator

        class BigramModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def forward(self, token_ids):
                logits = torch.zeros(
                    token_ids.shape[0],
                    token_ids.shape[1],
                    8,
                    device=token_ids.device,
                )
                logits[:, -1, 2] = 10.0
                logits[:, -1, 4] = 5.0
                return logits

        result = TextGenerator(BigramModel()).generate(
            torch.tensor([[1, 2, 1]], dtype=torch.long),
            GenerationConfig(
                max_new_tokens=1,
                no_repeat_ngram_size=2,
            ),
        )

        assert result.sequences[0, -1].item() == 4


class TestGenerationInferenceSafety:
    def test_restores_training_state_after_generation(self):
        from core.generation.engine import TextGenerator

        model = DeterministicLanguageModel()
        model.train()

        TextGenerator(model).generate(
            make_input(),
            GenerationConfig(max_new_tokens=2),
        )

        assert model.training is True

    def test_restores_evaluation_state_after_generation(self):
        from core.generation.engine import TextGenerator

        model = DeterministicLanguageModel()
        model.eval()

        TextGenerator(model).generate(
            make_input(),
            GenerationConfig(max_new_tokens=2),
        )

        assert model.training is False

    def test_generation_does_not_build_gradients(self):
        from core.generation.engine import TextGenerator

        class GradientCheckingModel(DeterministicLanguageModel):
            def forward(self, token_ids):
                assert torch.is_grad_enabled() is False
                return super().forward(token_ids)

        model = GradientCheckingModel()
        TextGenerator(model).generate(
            make_input(),
            GenerationConfig(max_new_tokens=2),
        )

        assert model.anchor.grad is None

    def test_restores_mixed_module_training_states(self):
        from core.generation.engine import TextGenerator

        class NestedModel(DeterministicLanguageModel):
            def __init__(self):
                super().__init__()
                self.child = nn.Dropout()
                self.child.eval()

        model = NestedModel()
        model.train()
        model.child.eval()

        TextGenerator(model).generate(
            make_input(),
            GenerationConfig(max_new_tokens=2),
        )

        assert model.training is True
        assert model.child.training is False


class TestBeamSearchGeneration:
    def test_beam_search_returns_sequence_scores(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(),
            GenerationConfig(max_new_tokens=3, num_beams=3),
        )

        assert result.sequences.shape[0] == 1
        assert result.sequences.shape[1] >= 3
        assert result.sequence_scores is not None
        assert result.sequence_scores.shape == (1,)

    def test_beam_search_supports_multiple_input_sequences(self):
        from core.generation.engine import TextGenerator

        input_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        result = TextGenerator(DeterministicLanguageModel()).generate(
            input_ids,
            GenerationConfig(max_new_tokens=2, num_beams=2),
        )

        assert result.sequences.shape[0] == 2
        assert result.generated_lengths.shape == (2,)
        assert result.finished.shape == (2,)
        assert result.sequence_scores.shape == (2,)

    def test_greedy_generation_does_not_return_beam_scores(self):
        from core.generation.engine import TextGenerator

        result = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(),
            GenerationConfig(max_new_tokens=2),
        )

        assert result.sequence_scores is None


class TestGenerationInputValidation:
    def test_rejects_non_tensor_input(self):
        from core.generation.engine import TextGenerator

        with pytest.raises((TypeError, ValueError)):
            TextGenerator(DeterministicLanguageModel()).generate(
                [[1, 2]],
                GenerationConfig(max_new_tokens=1),
            )

    def test_rejects_one_dimensional_input(self):
        from core.generation.engine import TextGenerator

        with pytest.raises(ValueError):
            TextGenerator(DeterministicLanguageModel()).generate(
                torch.tensor([1, 2]),
                GenerationConfig(max_new_tokens=1),
            )

    def test_rejects_empty_sequence(self):
        from core.generation.engine import TextGenerator

        with pytest.raises(ValueError):
            TextGenerator(DeterministicLanguageModel()).generate(
                torch.empty((1, 0), dtype=torch.long),
                GenerationConfig(max_new_tokens=1),
            )

    def test_rejects_non_integer_token_ids(self):
        from core.generation.engine import TextGenerator

        with pytest.raises((TypeError, ValueError)):
            TextGenerator(DeterministicLanguageModel()).generate(
                torch.tensor([[1.0, 2.0]]),
                GenerationConfig(max_new_tokens=1),
            )

    def test_rejects_empty_batch(self):
        from core.generation.engine import TextGenerator

        with pytest.raises(ValueError):
            TextGenerator(DeterministicLanguageModel()).generate(
                torch.empty((0, 2), dtype=torch.long),
                GenerationConfig(max_new_tokens=1),
            )

    def test_rejects_out_of_vocabulary_input_ids(self):
        from core.generation.engine import TextGenerator

        with pytest.raises(ValueError):
            TextGenerator(DeterministicLanguageModel()).generate(
                torch.tensor([[1, 9]], dtype=torch.long),
                GenerationConfig(max_new_tokens=1),
            )


class TestAdvancedSamplingIntegration:
    def test_generation_passes_advanced_sampling_settings(self, monkeypatch):
        from core.generation.engine import TextGenerator
        import core.generation.engine as generation_engine

        captured = {}

        def fake_sample_next_token(logits, **kwargs):
            captured.update(kwargs)
            return torch.tensor([3], device=logits.device)

        monkeypatch.setattr(
            generation_engine,
            "sample_next_token",
            fake_sample_next_token,
        )

        config = GenerationConfig(
            max_new_tokens=1,
            do_sample=True,
            typical_p=0.85,
            min_p=0.12,
            epsilon_cutoff=0.01,
            eta_cutoff=0.02,
        )

        result = TextGenerator(DeterministicLanguageModel()).generate(
            make_input(),
            config,
        )

        assert result.sequences.tolist() == [[1, 2, 3]]
        assert captured["typical_p"] == 0.85
        assert captured["min_p"] == 0.12
        assert captured["epsilon_cutoff"] == 0.01
        assert captured["eta_cutoff"] == 0.02


class TestInvalidModelLogits:
    @pytest.mark.parametrize(
        "invalid_value, message",
        [
            (float("nan"), "invalid values"),
            (float("inf"), "invalid values"),
            (float("-inf"), "no valid next-token logits"),
        ],
    )
    def test_rejects_invalid_next_token_logits(self, invalid_value, message):
        from core.generation.engine import TextGenerator

        class InvalidLogitsModel(nn.Module):
            vocab_size = 8

            def forward(self, token_ids):
                logits = torch.zeros(
                    token_ids.shape[0],
                    token_ids.shape[1],
                    self.vocab_size,
                    device=token_ids.device,
                )
                logits[:, -1, 3] = invalid_value
                if invalid_value == float("-inf"):
                    logits[:, -1, :] = float("-inf")
                return logits

        with pytest.raises(ValueError, match=message):
            TextGenerator(InvalidLogitsModel()).generate(
                make_input(),
                GenerationConfig(max_new_tokens=1),
            )
