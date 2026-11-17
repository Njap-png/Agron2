from copy import deepcopy

import torch

from training.pretraining.collator import collate_pretraining_batch
from pretraining_pipeline_fixtures import (
    build_environment,
    make_approved_document,
    make_dataset,
    write_manifest,
)


def test_synthetic_pretraining_dataset_to_collator_pipeline(tmp_path):
    environment = build_environment(tmp_path)

    documents = [
        make_approved_document(
            environment,
            "train-short",
            "abc",
            "train",
        ),
        make_approved_document(
            environment,
            "train-long",
            "abcdefgh",
            "train",
        ),
        make_approved_document(
            environment,
            "validation-document",
            "valid",
            "validation",
        ),
        make_approved_document(
            environment,
            "test-document",
            "xy",
            "test",
        ),
    ]

    write_manifest(environment, documents)

    train_dataset = make_dataset(environment, "train")
    validation_dataset = make_dataset(environment, "validation")
    test_dataset = make_dataset(environment, "test")

    assert len(train_dataset) == 3
    assert len(validation_dataset) == 2
    assert len(test_dataset) == 1

    assert train_dataset.document_ids == [
        "train-short",
        "train-long",
    ]
    assert validation_dataset.document_ids == [
        "validation-document",
    ]
    assert test_dataset.document_ids == [
        "test-document",
    ]

    assert all(item["split"] == "train" for item in train_dataset)
    assert all(
        item["split"] == "validation"
        for item in validation_dataset
    )
    assert all(item["split"] == "test" for item in test_dataset)

    short_window = train_dataset[0]
    long_window = train_dataset[1]
    overlapping_window = train_dataset[2]

    assert short_window["input_ids"].tolist() == [97, 98, 99, 3]
    assert short_window["token_start"] == 0
    assert short_window["token_end"] == 4

    assert long_window["input_ids"].tolist() == [
        97, 98, 99, 100, 101
    ]
    assert long_window["window_id"] == 0
    assert long_window["token_start"] == 0
    assert long_window["token_end"] == 5

    assert overlapping_window["input_ids"].tolist() == [
        101, 102, 103, 104, 3
    ]
    assert overlapping_window["window_id"] == 1
    assert overlapping_window["token_start"] == 4
    assert overlapping_window["token_end"] == 9

    original_inputs = [
        item["input_ids"].clone()
        for item in (short_window, long_window)
    ]
    original_labels = [
        item["labels"].clone()
        for item in (short_window, long_window)
    ]

    batch = collate_pretraining_batch(
        [short_window, long_window],
        pad_token_id=0,
    )

    assert batch["input_ids"].shape == (2, 5)
    assert batch["labels"].shape == (2, 5)
    assert batch["input_ids"].dtype == torch.long
    assert batch["labels"].dtype == torch.long

    assert batch["sequence_lengths"].tolist() == [4, 5]

    assert batch["input_ids"][0].tolist() == [
        97, 98, 99, 3, 0
    ]
    assert batch["labels"][0].tolist() == [
        97, 98, 99, 3, -100
    ]

    assert batch["document_ids"] == [
        "train-short",
        "train-long",
    ]
    assert batch["source_ids"] == [
        environment["source_id"],
        environment["source_id"],
    ]
    assert batch["splits"] == ["train", "train"]
    assert batch["window_ids"] == [0, 0]
    assert batch["token_starts"] == [0, 0]
    assert batch["token_ends"] == [4, 5]

    for index, item in enumerate((short_window, long_window)):
        assert torch.equal(
            item["input_ids"],
            original_inputs[index],
        )
        assert torch.equal(
            item["labels"],
            original_labels[index],
        )

    assert torch.all(batch["labels"][0, 4:] == -100)


def test_pipeline_preserves_document_boundaries_and_split_isolation(
    tmp_path,
):
    environment = build_environment(tmp_path)

    documents = [
        make_approved_document(
            environment,
            "first-train-document",
            "abcdefgh",
            "train",
        ),
        make_approved_document(
            environment,
            "second-train-document",
            "wxyz",
            "train",
        ),
        make_approved_document(
            environment,
            "validation-only-document",
            "valid",
            "validation",
        ),
        make_approved_document(
            environment,
            "test-only-document",
            "test",
            "test",
        ),
    ]

    write_manifest(environment, documents)

    train_dataset = make_dataset(environment, "train")
    validation_dataset = make_dataset(environment, "validation")

    train_document_ids = {
        item["document_id"] for item in train_dataset
    }
    validation_document_ids = {
        item["document_id"] for item in validation_dataset
    }

    assert train_document_ids == {
        "first-train-document",
        "second-train-document",
    }
    assert validation_document_ids == {
        "validation-only-document",
    }
    assert train_document_ids.isdisjoint(validation_document_ids)

    for dataset in (train_dataset, validation_dataset):
        for item in dataset:
            assert item["token_end"] - item["token_start"] == (
                item["input_ids"].numel()
            )

    for document_id in dataset_document_ids(train_dataset):
        windows = [
            item
            for item in train_dataset
            if item["document_id"] == document_id
        ]

        assert [item["window_id"] for item in windows] == list(
            range(len(windows))
        )


def dataset_document_ids(dataset):
    return list(dict.fromkeys(
        item["document_id"] for item in dataset
    ))
