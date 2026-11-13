import pytest
import torch

from training.sft_dataset import (
    SFTDataset,
    collate_sft_batch,
)


class CharacterTokenizer:
    """Small deterministic tokenizer for isolated dataset tests."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    context_length = 512

    class Encoding:
        def __init__(self, text):
            self.ids = [ord(char) + 3 for char in text]
            self.offsets = [
                (index, index + 1)
                for index in range(len(text))
            ]

    class Backend:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return CharacterTokenizer.Encoding(text)

    def __init__(self):
        self.tokenizer = self.Backend()


@pytest.fixture
def tokenizer():
    return CharacterTokenizer()


@pytest.fixture
def source_files(tmp_path):
    data_dir = tmp_path / "processed_expanded"
    data_dir.mkdir()

    (data_dir / "english.txt").write_text(
        "User: Explain variables.\n"
        "Assistant: A variable stores a value.\n\n"
        "User: Explain functions.\n"
        "Assistant: A function performs a reusable task.\n",
        encoding="utf-8",
    )

    (data_dir / "cybersecurity.txt").write_text(
        "System: Follow defensive cybersecurity principles.\n"
        "User: Explain firewalls.\n"
        "Assistant: A firewall filters network traffic.\n\n"
        "User: Explain encryption.\n"
        "Assistant: Encryption protects information.\n",
        encoding="utf-8",
    )

    return data_dir


def test_dataset_loads_conversations(source_files, tokenizer):
    dataset = SFTDataset(
        data_dir=source_files,
        tokenizer=tokenizer,
        subjects=["english"],
    )

    assert len(dataset) == 2


def test_dataset_preserves_subject_and_example_identity(
    source_files,
    tokenizer,
):
    dataset = SFTDataset(
        data_dir=source_files,
        tokenizer=tokenizer,
        subjects=["english"],
    )

    first = dataset[0]

    assert first["subject"] == "english"
    assert first["example_id"] == 1
    assert first["window_id"] == 0


def test_dataset_masks_prompt_and_trains_answer(source_files, tokenizer):
    dataset = SFTDataset(
        data_dir=source_files,
        tokenizer=tokenizer,
        subjects=["english"],
    )

    item = dataset[0]

    assert len(item["input_ids"]) == len(item["labels"])
    assert any(label == -100 for label in item["labels"])
    assert any(label != -100 for label in item["labels"])

    trained_ids = [
        token_id
        for token_id, label in zip(
            item["input_ids"],
            item["labels"],
        )
        if label != -100
    ]

    assert trained_ids[-1] == tokenizer.eos_token_id


def test_cybersecurity_instruction_is_repeated(
    source_files,
    tokenizer,
):
    dataset = SFTDataset(
        data_dir=source_files,
        tokenizer=tokenizer,
        subjects=["cybersecurity"],
    )

    assert len(dataset) == 2

    for index in range(len(dataset)):
        item = dataset[index]
        decoded_context = "".join(
            chr(token_id - 3)
            for token_id, label in zip(
                item["input_ids"],
                item["labels"],
            )
            if token_id > 2 and label == -100
        )

        assert "Follow defensive cybersecurity principles." in (
            decoded_context
        )


def test_dataset_never_exceeds_context_length(
    source_files,
    tokenizer,
):
    dataset = SFTDataset(
        data_dir=source_files,
        tokenizer=tokenizer,
        subjects=["english", "cybersecurity"],
        max_length=512,
        overlap=128,
    )

    for item in dataset:
        assert len(item["input_ids"]) <= 512
        assert len(item["labels"]) <= 512


def test_long_answers_are_split_into_ordered_windows(
    tmp_path,
    tokenizer,
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    answer = "A" * 900

    (data_dir / "english.txt").write_text(
        f"User: Explain this topic.\nAssistant: {answer}\n",
        encoding="utf-8",
    )

    dataset = SFTDataset(
        data_dir=data_dir,
        tokenizer=tokenizer,
        subjects=["english"],
        max_length=512,
        overlap=128,
    )

    windows = list(dataset)

    assert len(windows) > 1

    # The character tokenizer produces one token per character.
    # The answer boundary is immediately after "Assistant:".
    # Therefore, the leading space is part of the supervised answer.
    expected_answer_ids = [
        ord(char) + 3 for char in " " + answer
    ]

    supervised_answer_ids = []
    eos_positions = []
    answer_cursor = 0

    prompt_length = (
        1 + len("User: Explain this topic.\nAssistant:")
    )

    effective_overlap = 128

    for index, item in enumerate(windows):
        assert len(item["input_ids"]) <= 512
        assert len(item["input_ids"]) == len(item["labels"])
        assert item["window_id"] == index

        supervised_positions = [
            position
            for position, label in enumerate(item["labels"])
            if label != -100
        ]

        assert supervised_positions

        first_target_position = supervised_positions[0]

        if index > 0:
            expected_context = expected_answer_ids[
                max(0, answer_cursor - effective_overlap):answer_cursor
            ]

            actual_context = item["input_ids"][
                prompt_length:first_target_position
            ]

            context_labels = item["labels"][
                prompt_length:first_target_position
            ]

            # Previous answer tokens appear as context but are masked.
            assert actual_context == expected_context
            assert all(label == -100 for label in context_labels)

        for position in supervised_positions:
            label = item["labels"][position]

            if label == tokenizer.eos_token_id:
                eos_positions.append((index, position))
            else:
                supervised_answer_ids.append(label)
                answer_cursor += 1

    # Every answer token must be supervised once, in original order.
    assert supervised_answer_ids == expected_answer_ids

    # EOS must appear exactly once, in the final window.
    assert len(eos_positions) == 1
    assert eos_positions[0][0] == len(windows) - 1
    assert windows[-1]["labels"][-1] == tokenizer.eos_token_id

    for item in windows[:-1]:
        assert tokenizer.eos_token_id not in item["labels"]

def test_collator_pads_inputs_and_masks_labels(tokenizer):
    batch = [
        {
            "input_ids": [1, 10, 11, 2],
            "labels": [-100, -100, 11, 2],
            "attention_mask": [1, 1, 1, 1],
            "subject": "english",
            "example_id": 1,
            "window_id": 0,
        },
        {
            "input_ids": [1, 12, 2],
            "labels": [-100, 12, 2],
            "attention_mask": [1, 1, 1],
            "subject": "mathematics",
            "example_id": 2,
            "window_id": 0,
        },
    ]

    result = collate_sft_batch(
        batch,
        pad_token_id=tokenizer.pad_token_id,
    )

    assert result["input_ids"].shape == (2, 4)
    assert result["labels"].shape == (2, 4)
    assert result["attention_mask"].shape == (2, 4)

    assert result["input_ids"][1, -1].item() == 0
    assert result["labels"][1, -1].item() == -100
    assert result["attention_mask"][1, -1].item() == 0

    assert result["subjects"] == ["english", "mathematics"]
    assert result["example_ids"] == [1, 2]


def test_collator_rejects_empty_batch():
    with pytest.raises(ValueError, match="empty"):
        collate_sft_batch([], pad_token_id=0)


def test_oversized_prompt_is_reported_without_stopping_loading(
    tmp_path,
    tokenizer,
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    long_prompt = "X" * 600

    (data_dir / "english.txt").write_text(
        f"User: {long_prompt}\n"
        "Assistant: This answer belongs to an oversized prompt.\n\n"
        "User: Explain variables.\n"
        "Assistant: A variable stores a value.\n",
        encoding="utf-8",
    )

    dataset = SFTDataset(
        data_dir=data_dir,
        tokenizer=tokenizer,
        subjects=["english"],
        max_length=512,
        overlap=128,
    )

    assert dataset.source_example_count == 2
    assert dataset.accepted_example_count == 1
    assert len(dataset.skipped_examples) == 1
    assert dataset.skipped_counts == {"english": 1}

    skipped = dataset.skipped_examples[0]

    assert skipped["subject"] == "english"
    assert skipped["example_id"] == 1
    assert skipped["reason"] == "prompt_exceeds_context"
    assert skipped["prompt_token_count"] > 512

    assert len(dataset) == 1
    assert dataset[0]["example_id"] == 2
