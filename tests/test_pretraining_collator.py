"""Tests for raw-text pretraining batch collation."""

import pytest
import torch

from training.pretraining.collator import collate_pretraining_batch


def make_example(
    input_ids,
    document_id="doc-1",
    source_id="source-1",
    split="train",
    window_id=0,
    token_start=0,
):
    input_tensor = torch.tensor(input_ids, dtype=torch.long)
    return {
        "input_ids": input_tensor,
        "labels": input_tensor.clone(),
        "document_id": document_id,
        "source_id": source_id,
        "split": split,
        "window_id": window_id,
        "token_start": token_start,
        "token_end": token_start + len(input_ids),
    }


def test_collates_equal_length_examples_without_padding():
    batch = [
        make_example([4, 5, 6]),
        make_example([7, 8, 9], document_id="doc-2"),
    ]

    result = collate_pretraining_batch(batch)

    assert result["input_ids"].tolist() == [[4, 5, 6], [7, 8, 9]]
    assert result["labels"].tolist() == [[4, 5, 6], [7, 8, 9]]
    assert result["sequence_lengths"].tolist() == [3, 3]


def test_right_pads_inputs_and_masks_padded_labels():
    batch = [
        make_example([4, 5, 6, 7]),
        make_example([8, 9]),
    ]

    result = collate_pretraining_batch(batch, pad_token_id=0)

    assert result["input_ids"].tolist() == [
        [4, 5, 6, 7],
        [8, 9, 0, 0],
    ]
    assert result["labels"].tolist() == [
        [4, 5, 6, 7],
        [8, 9, -100, -100],
    ]
    assert result["sequence_lengths"].tolist() == [4, 2]


def test_preserves_document_and_window_metadata():
    batch = [
        make_example(
            [4, 5, 6],
            document_id="doc-a",
            source_id="source-a",
            window_id=2,
            token_start=8,
        ),
        make_example(
            [7, 8],
            document_id="doc-b",
            source_id="source-b",
            window_id=1,
            token_start=3,
        ),
    ]

    result = collate_pretraining_batch(batch)

    assert result["document_ids"] == ["doc-a", "doc-b"]
    assert result["source_ids"] == ["source-a", "source-b"]
    assert result["splits"] == ["train", "train"]
    assert result["window_ids"] == [2, 1]
    assert result["token_starts"] == [8, 3]
    assert result["token_ends"] == [11, 5]


def test_does_not_modify_original_examples():
    first = make_example([4, 5, 6])
    second = make_example([7, 8])
    original_first = first["input_ids"].clone()
    original_second = second["input_ids"].clone()

    collate_pretraining_batch([first, second])

    assert torch.equal(first["input_ids"], original_first)
    assert torch.equal(second["input_ids"], original_second)
    assert first["labels"].tolist() == [4, 5, 6]
    assert second["labels"].tolist() == [7, 8]


def test_uses_configured_padding_token():
    batch = [
        make_example([4, 5, 6]),
        make_example([7, 8]),
    ]

    result = collate_pretraining_batch(batch, pad_token_id=99)

    assert result["input_ids"][1].tolist() == [7, 8, 99]


def test_returns_long_tensors_for_model_inputs_and_labels():
    result = collate_pretraining_batch([
        make_example([4, 5, 6]),
        make_example([7, 8]),
    ])

    assert result["input_ids"].dtype == torch.long
    assert result["labels"].dtype == torch.long
    assert result["sequence_lengths"].dtype == torch.long
    assert result["input_ids"].ndim == 2
    assert result["labels"].ndim == 2


def test_rejects_empty_batch():
    with pytest.raises(ValueError, match="empty batch"):
        collate_pretraining_batch([])


@pytest.mark.parametrize("pad_token_id", [-1, 1.5, True, "0"])
def test_rejects_invalid_padding_token(pad_token_id):
    with pytest.raises(ValueError, match="pad_token_id"):
        collate_pretraining_batch(
            [make_example([4, 5])],
            pad_token_id=pad_token_id,
        )


def test_rejects_non_dictionary_item():
    with pytest.raises(TypeError, match="must be a dictionary"):
        collate_pretraining_batch([torch.tensor([4, 5])])


def test_rejects_missing_fields():
    example = make_example([4, 5])
    del example["document_id"]

    with pytest.raises(ValueError, match="missing fields"):
        collate_pretraining_batch([example])


def test_rejects_non_tensor_inputs():
    example = make_example([4, 5])
    example["input_ids"] = [4, 5]

    with pytest.raises(TypeError, match="input_ids must be a torch.Tensor"):
        collate_pretraining_batch([example])


def test_rejects_non_long_tensors():
    example = make_example([4, 5])
    example["input_ids"] = example["input_ids"].float()

    with pytest.raises(TypeError, match="torch.long"):
        collate_pretraining_batch([example])


def test_rejects_two_dimensional_example_tensors():
    example = make_example([4, 5])
    example["input_ids"] = example["input_ids"].unsqueeze(0)

    with pytest.raises(ValueError, match="must be 1D"):
        collate_pretraining_batch([example])


def test_rejects_sequences_shorter_than_two_tokens():
    with pytest.raises(ValueError, match="at least two input tokens"):
        collate_pretraining_batch([make_example([4])])


def test_rejects_mismatched_input_and_label_lengths():
    example = make_example([4, 5, 6])
    example["labels"] = torch.tensor([4, 5], dtype=torch.long)

    with pytest.raises(ValueError, match="inconsistent"):
        collate_pretraining_batch([example])


def test_rejects_negative_input_token_ids():
    with pytest.raises(ValueError, match="negative input token"):
        collate_pretraining_batch([make_example([4, -1])])


def test_rejects_negative_labels():
    example = make_example([4, 5])
    example["labels"] = torch.tensor([4, -100], dtype=torch.long)

    with pytest.raises(ValueError, match="negative label"):
        collate_pretraining_batch([example])


def test_rejects_mixed_splits():
    batch = [
        make_example([4, 5], split="train"),
        make_example([6, 7], split="validation"),
    ]

    with pytest.raises(ValueError, match="cannot mix dataset splits"):
        collate_pretraining_batch(batch)


def test_rejects_invalid_split():
    with pytest.raises(ValueError, match="invalid split"):
        collate_pretraining_batch([
            make_example([4, 5], split="development")
        ])


@pytest.mark.parametrize(
    "field,value",
    [
        ("window_id", -1),
        ("token_start", -1),
        ("token_end", 0),
    ],
)
def test_rejects_invalid_offsets(field, value):
    example = make_example([4, 5])
    example[field] = value

    with pytest.raises(ValueError, match="invalid window/token offsets"):
        collate_pretraining_batch([example])


def test_rejects_offsets_that_do_not_match_sequence_length():
    example = make_example([4, 5, 6])
    example["token_end"] = 10

    with pytest.raises(ValueError, match="offsets do not match"):
        collate_pretraining_batch([example])


@pytest.mark.parametrize(
    "field,value",
    [
        ("window_id", True),
        ("token_start", 1.5),
        ("token_end", "3"),
    ],
)
def test_rejects_non_integer_offsets(field, value):
    example = make_example([4, 5])
    example[field] = value

    with pytest.raises(TypeError, match="must be an integer"):
        collate_pretraining_batch([example])


def test_rejects_blank_document_or_source_ids():
    example = make_example([4, 5])
    example["document_id"] = " "

    with pytest.raises(ValueError, match="invalid document_id"):
        collate_pretraining_batch([example])


def test_collator_output_is_compatible_with_shifted_causal_labels():
    batch = [
        make_example([4, 5, 6, 7]),
        make_example([8, 9]),
    ]

    result = collate_pretraining_batch(batch)

    shifted_labels = result["labels"][:, 1:]

    assert shifted_labels.tolist() == [
        [5, 6, 7],
        [9, -100, -100],
    ]
