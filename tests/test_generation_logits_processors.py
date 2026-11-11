import pytest
import torch

from core.generation.logits_processors import (
    MinLengthProcessor,
    NoRepeatNGramProcessor,
    RepetitionPenaltyProcessor,
    SuppressTokensProcessor,
)


def test_repetition_penalty_positive_logits():
    processor = RepetitionPenaltyProcessor(2.0)
    input_ids = torch.tensor([[1, 2, 1]])
    scores = torch.tensor([[1.0, 4.0, 6.0, 8.0]])

    result = processor(input_ids, scores)

    assert result[0, 1].item() == 2.0
    assert result[0, 2].item() == 3.0
    assert result[0, 0].item() == 1.0
    assert result[0, 3].item() == 8.0


def test_repetition_penalty_negative_logits():
    processor = RepetitionPenaltyProcessor(2.0)
    input_ids = torch.tensor([[1]])
    scores = torch.tensor([[1.0, -4.0, 3.0]])

    result = processor(input_ids, scores)

    assert result[0, 1].item() == -8.0


def test_repetition_penalty_does_not_mutate_input():
    processor = RepetitionPenaltyProcessor(2.0)
    input_ids = torch.tensor([[1]])
    scores = torch.tensor([[1.0, 4.0]])

    original = scores.clone()
    processor(input_ids, scores)

    assert torch.equal(scores, original)


def test_repetition_penalty_one_is_no_op():
    processor = RepetitionPenaltyProcessor(1.0)
    input_ids = torch.tensor([[1]])
    scores = torch.tensor([[1.0, 4.0]])

    result = processor(input_ids, scores)

    assert result is scores


@pytest.mark.parametrize("penalty", [0, -1, float("nan"), float("inf"), True, None])
def test_invalid_repetition_penalty(penalty):
    with pytest.raises(ValueError):
        RepetitionPenaltyProcessor(penalty)


def test_no_repeat_bigram_blocks_previous_continuation():
    processor = NoRepeatNGramProcessor(2)
    input_ids = torch.tensor([[1, 2, 3, 1]])
    scores = torch.zeros((1, 5))

    result = processor(input_ids, scores)

    assert torch.isneginf(result[0, 2])
    assert torch.isfinite(result[0, 0])


def test_no_repeat_trigram_blocks_previous_continuation():
    processor = NoRepeatNGramProcessor(3)
    input_ids = torch.tensor([[1, 2, 3, 4, 1, 2]])
    scores = torch.zeros((1, 6))

    result = processor(input_ids, scores)

    assert torch.isneginf(result[0, 3])


def test_no_repeat_ngram_is_batch_independent():
    processor = NoRepeatNGramProcessor(2)
    input_ids = torch.tensor([
        [1, 2, 3, 1],
        [4, 2, 3, 4],
    ])
    scores = torch.zeros((2, 6))

    result = processor(input_ids, scores)

    assert torch.isneginf(result[0, 2])
    assert torch.isneginf(result[1, 2])
    assert torch.isfinite(result[0, 4])
    assert torch.isfinite(result[1, 1])


def test_no_repeat_short_sequence_has_no_banned_tokens():
    processor = NoRepeatNGramProcessor(3)
    input_ids = torch.tensor([[1]])
    scores = torch.zeros((1, 5))

    result = processor(input_ids, scores)

    assert torch.equal(result, scores)


@pytest.mark.parametrize("size", [-1, 1.5, True, None])
def test_invalid_ngram_size(size):
    with pytest.raises(ValueError):
        NoRepeatNGramProcessor(size)


def test_suppress_tokens():
    processor = SuppressTokensProcessor([1, 3])
    input_ids = torch.tensor([[0, 2]])
    scores = torch.zeros((1, 5))

    result = processor(input_ids, scores)

    assert torch.isneginf(result[0, 1])
    assert torch.isneginf(result[0, 3])
    assert torch.isfinite(result[0, 0])
    assert torch.isfinite(result[0, 2])


def test_suppress_tokens_does_not_mutate_input():
    processor = SuppressTokensProcessor([1])
    input_ids = torch.tensor([[0]])
    scores = torch.zeros((1, 3))
    original = scores.clone()

    processor(input_ids, scores)

    assert torch.equal(scores, original)


def test_empty_suppression_is_no_op():
    processor = SuppressTokensProcessor([])
    input_ids = torch.tensor([[0]])
    scores = torch.zeros((1, 3))

    assert processor(input_ids, scores) is scores


@pytest.mark.parametrize(
    "tokens",
    [[-1], [1, 1], [True], [1.5], "1,2"],
)
def test_invalid_suppressed_tokens(tokens):
    with pytest.raises(ValueError):
        SuppressTokensProcessor(tokens)


def test_suppressed_token_outside_vocabulary():
    processor = SuppressTokensProcessor([5])
    input_ids = torch.tensor([[0]])
    scores = torch.zeros((1, 5))

    with pytest.raises(ValueError):
        processor(input_ids, scores)


def test_min_length_suppresses_eos_for_short_sequences():
    processor = MinLengthProcessor(eos_token_id=2, min_new_tokens=3)
    input_ids = torch.tensor([[1, 4], [1, 5]])
    scores = torch.zeros((2, 6))
    lengths = torch.tensor([1, 2])

    result = processor(input_ids, scores, lengths)

    assert torch.isneginf(result[:, 2]).all()
    assert torch.isfinite(result[:, 1]).all()


def test_min_length_allows_eos_after_minimum():
    processor = MinLengthProcessor(eos_token_id=2, min_new_tokens=3)
    input_ids = torch.tensor([[1, 4, 5, 6]])
    scores = torch.zeros((1, 7))
    lengths = torch.tensor([3])

    result = processor(input_ids, scores, lengths)

    assert torch.isfinite(result[0, 2])


def test_min_length_handles_mixed_batch_lengths():
    processor = MinLengthProcessor(eos_token_id=2, min_new_tokens=3)
    input_ids = torch.tensor([[1, 4], [1, 5]])
    scores = torch.zeros((2, 6))
    lengths = torch.tensor([1, 3])

    result = processor(input_ids, scores, lengths)

    assert torch.isneginf(result[0, 2])
    assert torch.isfinite(result[1, 2])


def test_min_length_without_eos_is_no_op():
    processor = MinLengthProcessor(None, 3)
    input_ids = torch.tensor([[1]])
    scores = torch.zeros((1, 4))

    assert torch.equal(processor(input_ids, scores), scores)


def test_min_length_requires_generated_lengths():
    processor = MinLengthProcessor(2, 3)
    input_ids = torch.tensor([[1]])
    scores = torch.zeros((1, 4))

    with pytest.raises(ValueError):
        processor(input_ids, scores)


def test_invalid_min_length_arguments():
    with pytest.raises(ValueError):
        MinLengthProcessor(-1, 2)

    with pytest.raises(ValueError):
        MinLengthProcessor(2, -1)

    with pytest.raises(ValueError):
        MinLengthProcessor(True, 2)


@pytest.mark.parametrize(
    "input_ids,scores",
    [
        (torch.tensor([1, 2]), torch.zeros((1, 4))),
        (torch.tensor([[1]]), torch.zeros(4)),
        (torch.tensor([[1], [2]]), torch.zeros((1, 4))),
        (torch.tensor([[5]]), torch.zeros((1, 4))),
        (torch.tensor([[1.0]]), torch.zeros((1, 4))),
        (torch.tensor([[1]]), torch.zeros((1, 0))),
    ],
)
def test_processors_reject_invalid_tensor_inputs(input_ids, scores):
    processor = SuppressTokensProcessor([2])

    with pytest.raises((TypeError, ValueError)):
        processor(input_ids, scores)


def test_min_length_rejects_invalid_generated_lengths():
    processor = MinLengthProcessor(2, 3)
    input_ids = torch.tensor([[1]])
    scores = torch.zeros((1, 4))

    with pytest.raises(ValueError):
        processor(input_ids, scores, torch.tensor([[1]]))


def test_min_length_rejects_eos_outside_vocabulary():
    processor = MinLengthProcessor(5, 3)
    input_ids = torch.tensor([[1]])
    scores = torch.zeros((1, 4))
    lengths = torch.tensor([1])

    with pytest.raises(ValueError):
        processor(input_ids, scores, lengths)
