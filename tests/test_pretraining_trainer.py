from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from training.pretraining import trainer as trainer_module
from training.pretraining.trainer import PretrainingTrainer


def make_config():
    return {
        "training": {
            "seed": 42,
            "epochs": 2,
            "batch_size": 2,
            "gradient_accumulation_steps": 2,
            "learning_rate": 0.0003,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "max_length": 32,
            "scheduler": "cosine",
            "warmup_fraction": 0.1,
            "mixed_precision": "none",
            "checkpoint_interval_optimizer_steps": 10,
        },
        "paths": {
            "model_config": "configs/model_config.json",
            "initial_checkpoint_dir": "checkpoints/agron2/initialization",
            "manifest": "data/manifests/pretraining_corpus_manifest.json",
            "registry": "data/manifests/pretraining_source_registry.json",
            "documents_dir": "data/raw/pretraining/documents",
            "tokenizer_path": "data/processed_expanded/agron_tokenizer.json",
            "tokenizer_metadata_path": "data/processed_expanded/tokenizer_metadata.json",
            "checkpoint_dir": "checkpoints/agron2/pretraining",
        },
        "validation": {"batch_size": 2},
    }


def make_document(
    document_id="document-001",
    source_id="source-001",
    split="train",
):
    return {
        "document_id": document_id,
        "source_id": source_id,
        "split": split,
        "review": {"overall_status": "approved"},
        "license": {"review_status": "approved"},
    }


def make_registry_source(source_id="source-001"):
    return {
        "source_id": source_id,
        "approval_status": "approved",
        "license_review_status": "approved",
        "content_review_status": "approved",
        "access_review_status": "approved",
    }


def make_progress():
    return {
        "optimizer_step": 0,
        "epochs_completed": 0,
        "epoch": 0,
        "epoch_loss_sum": 0.0,
        "epoch_token_count": 0,
        "epoch_micro_batches": 0,
        "last_validation_loss": None,
        "best_validation_loss": None,
        "gradient_accumulation_pending": False,
    }


class TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size=8, hidden_size=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        return self.output(self.embedding(input_ids))


class TinyValidationDataset:
    def __init__(self):
        self.items = [
            {
                "input_ids": [1, 2, 3],
                "labels": [1, 2, 3],
            },
            {
                "input_ids": [2, 3, 4],
                "labels": [2, 3, 4],
            },
        ]

    def __getitem__(self, index):
        return self.items[index]

    def __len__(self):
        return len(self.items)


def make_validation_trainer(model_training=True):
    model = TinyLanguageModel()
    model.train(model_training)

    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.model = model
    instance.validation_dataset = TinyValidationDataset()
    instance.validation_config = {"batch_size": 2}
    instance.tokenizer = SimpleNamespace(pad_token_id=0)
    instance.device = torch.device("cpu")
    instance._move_batch = lambda batch: {
        key: value.to(torch.device("cpu"))
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }
    return instance


@pytest.mark.parametrize(
    ("total_updates", "fraction", "expected"),
    [
        (1, 0.1, 0),
        (2, 0.1, 1),
        (10, 0.1, 1),
        (11, 0.1, 2),
        (100, 0.1, 10),
    ],
)
def test_calculate_warmup_steps_reserves_an_update(
    total_updates, fraction, expected
):
    assert PretrainingTrainer._calculate_warmup_steps(
        total_updates, fraction
    ) == expected


@pytest.mark.parametrize("total_updates", [0, -1, True, 1.5])
def test_calculate_warmup_steps_rejects_invalid_update_counts(
    total_updates,
):
    with pytest.raises(ValueError, match="positive integer"):
        PretrainingTrainer._calculate_warmup_steps(total_updates, 0.1)


def test_validate_config_accepts_valid_configuration():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    config = make_config()

    instance.training_config = config["training"]
    instance.paths = config["paths"]
    instance.validation_config = config["validation"]

    instance._validate_config()


def test_validate_config_rejects_missing_training_field():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    config = make_config()
    del config["training"]["learning_rate"]

    instance.training_config = config["training"]
    instance.paths = config["paths"]
    instance.validation_config = config["validation"]

    with pytest.raises(ValueError, match="missing or unexpected fields"):
        instance._validate_config()


@pytest.mark.parametrize("epochs", [0, -1, True, 1.5])
def test_validate_config_rejects_invalid_epoch_count(epochs):
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    config = make_config()
    config["training"]["epochs"] = epochs

    instance.training_config = config["training"]
    instance.paths = config["paths"]
    instance.validation_config = config["validation"]

    with pytest.raises((TypeError, ValueError)):
        instance._validate_config()


def test_validate_config_rejects_non_cosine_scheduler():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    config = make_config()
    config["training"]["scheduler"] = "linear"

    instance.training_config = config["training"]
    instance.paths = config["paths"]
    instance.validation_config = config["validation"]

    with pytest.raises(ValueError, match="cosine"):
        instance._validate_config()


def test_validate_config_rejects_invalid_warmup_fraction():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    config = make_config()
    config["training"]["warmup_fraction"] = 1.0

    instance.training_config = config["training"]
    instance.paths = config["paths"]
    instance.validation_config = config["validation"]

    with pytest.raises(ValueError, match="warmup_fraction"):
        instance._validate_config()


def test_validate_config_rejects_invalid_validation_batch_size():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    config = make_config()
    config["validation"]["batch_size"] = 0

    instance.training_config = config["training"]
    instance.paths = config["paths"]
    instance.validation_config = config["validation"]

    with pytest.raises(ValueError, match="batch_size"):
        instance._validate_config()


def test_approval_check_accepts_fully_approved_corpus():
    manifest = {
        "manifest_status": "approved_for_training",
        "documents": [make_document()],
    }
    registry = {"sources": [make_registry_source()]}

    PretrainingTrainer._assert_training_approved(manifest, registry)


def test_approval_check_rejects_unapproved_manifest():
    manifest = {
        "manifest_status": "under_review",
        "documents": [make_document()],
    }
    registry = {"sources": [make_registry_source()]}

    with pytest.raises(ValueError, match="approved_for_training"):
        PretrainingTrainer._assert_training_approved(manifest, registry)


@pytest.mark.parametrize(
    "field",
    [
        "approval_status",
        "license_review_status",
        "content_review_status",
        "access_review_status",
    ],
)
def test_approval_check_rejects_unapproved_source(field):
    source = make_registry_source()
    source[field] = "pending_review"

    manifest = {
        "manifest_status": "approved_for_training",
        "documents": [make_document()],
    }
    registry = {"sources": [source]}

    with pytest.raises(ValueError, match="not fully approved"):
        PretrainingTrainer._assert_training_approved(manifest, registry)


def test_approval_check_rejects_unapproved_document_license():
    document = make_document()
    document["license"]["review_status"] = "pending_review"

    manifest = {
        "manifest_status": "approved_for_training",
        "documents": [document],
    }
    registry = {"sources": [make_registry_source()]}

    with pytest.raises(ValueError, match="unapproved license"):
        PretrainingTrainer._assert_training_approved(manifest, registry)


def test_approval_check_rejects_unassigned_document():
    document = make_document()
    document["split"] = "unassigned"

    manifest = {
        "manifest_status": "approved_for_training",
        "documents": [document],
    }
    registry = {"sources": [make_registry_source()]}

    with pytest.raises(ValueError, match="assigned split"):
        PretrainingTrainer._assert_training_approved(manifest, registry)


def test_approval_check_rejects_empty_manifest():
    manifest = {
        "manifest_status": "approved_for_training",
        "documents": [],
    }
    registry = {"sources": [make_registry_source()]}

    with pytest.raises(ValueError, match="must contain documents"):
        PretrainingTrainer._assert_training_approved(manifest, registry)


def test_experiment_identity_uses_metadata_weight_filename(tmp_path):
    instance = PretrainingTrainer.__new__(PretrainingTrainer)

    model_config = tmp_path / "model.json"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_metadata = tmp_path / "tokenizer_metadata.json"
    checkpoint_dir = tmp_path / "initial"
    checkpoint_dir.mkdir()

    for path in (model_config, tokenizer_path, tokenizer_metadata):
        path.write_text("{}", encoding="utf-8")

    weights_path = checkpoint_dir / "verified_weights.safetensors"
    weights_path.write_bytes(b"test weights")

    metadata_path = checkpoint_dir / "metadata.json"
    metadata_path.write_text(
        '{"weights":{"file":"verified_weights.safetensors"}}',
        encoding="utf-8",
    )

    instance.initial_checkpoint_dir = checkpoint_dir
    instance.model_config_path = model_config
    instance.tokenizer_path = tokenizer_path
    instance.tokenizer_metadata_path = tokenizer_metadata
    instance.config_path = None
    instance.config = make_config()
    instance.training_config = instance.config["training"]
    instance.manifest_path = tmp_path / "manifest.json"
    instance.registry_path = tmp_path / "registry.json"
    instance.manifest = {"documents": []}
    instance.registry = {"sources": []}

    instance.manifest_path.write_text("{}", encoding="utf-8")
    instance.registry_path.write_text("{}", encoding="utf-8")

    identity = instance._build_experiment_identity()

    assert identity["initial_model_weights"]["sha256"]
    assert identity["initial_checkpoint_metadata"]["sha256"]
    assert identity["tokenizer"]["sha256"]
    assert identity["tokenizer_metadata"]["sha256"]


@pytest.mark.parametrize("filename", ["../outside.safetensors", "..\\outside.safetensors"])
def test_experiment_identity_rejects_unsafe_weight_filename(
    tmp_path, filename
):
    instance = PretrainingTrainer.__new__(PretrainingTrainer)

    model_config = tmp_path / "model.json"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_metadata = tmp_path / "tokenizer_metadata.json"
    checkpoint_dir = tmp_path / "initial"
    checkpoint_dir.mkdir()

    for path in (model_config, tokenizer_path, tokenizer_metadata):
        path.write_text("{}", encoding="utf-8")

    metadata_path = checkpoint_dir / "metadata.json"
    metadata_path.write_text(
        json_text := __import__("json").dumps(
            {"weights": {"file": filename}}
        ),
        encoding="utf-8",
    )

    instance.initial_checkpoint_dir = checkpoint_dir
    instance.model_config_path = model_config
    instance.tokenizer_path = tokenizer_path
    instance.tokenizer_metadata_path = tokenizer_metadata
    instance.config_path = None
    instance.config = make_config()
    instance.training_config = instance.config["training"]
    instance.manifest_path = tmp_path / "manifest.json"
    instance.registry_path = tmp_path / "registry.json"
    instance.manifest = {}
    instance.registry = {}

    instance.manifest_path.write_text("{}", encoding="utf-8")
    instance.registry_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="filename is invalid"):
        instance._build_experiment_identity()


def test_resume_progress_accepts_valid_initial_state():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.progress = make_progress()
    instance.train_dataset = [0, 1, 2]
    instance.training_config = {"epochs": 2}

    sampler_state = {
        "dataset_size": 3,
        "epoch": 0,
        "cursor": 0,
    }

    instance._validate_resume_progress(make_progress(), sampler_state)


def test_resume_progress_rejects_wrong_dataset_size():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.progress = make_progress()
    instance.train_dataset = [0, 1, 2]
    instance.training_config = {"epochs": 2}

    sampler_state = {
        "dataset_size": 4,
        "epoch": 0,
        "cursor": 0,
    }

    with pytest.raises(ValueError, match="dataset size"):
        instance._validate_resume_progress(make_progress(), sampler_state)


def test_resume_progress_rejects_pending_gradient_accumulation():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.progress = make_progress()
    instance.train_dataset = [0, 1, 2]
    instance.training_config = {"epochs": 2}

    progress = make_progress()
    progress["gradient_accumulation_pending"] = True

    sampler_state = {
        "dataset_size": 3,
        "epoch": 0,
        "cursor": 0,
    }

    with pytest.raises(ValueError, match="pending gradient"):
        instance._validate_resume_progress(progress, sampler_state)


def test_resume_progress_rejects_cursor_beyond_dataset():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.progress = make_progress()
    instance.train_dataset = [0, 1, 2]
    instance.training_config = {"epochs": 2}

    sampler_state = {
        "dataset_size": 3,
        "epoch": 0,
        "cursor": 4,
    }

    with pytest.raises(ValueError, match="cursor"):
        instance._validate_resume_progress(make_progress(), sampler_state)


@pytest.mark.parametrize(
    (
        "epoch",
        "completed",
        "sampler_epoch",
        "cursor",
        "token_count",
        "micro_batches",
        "loss_sum",
    ),
    [
        (1, 0, 0, 2, 4, 1, 2.0),
        (1, 1, 1, 0, 0, 0, 0.0),
        (2, 2, 1, 3, 0, 0, 0.0),
    ],
)
def test_resume_progress_accepts_consistent_epoch_states(
    epoch,
    completed,
    sampler_epoch,
    cursor,
    token_count,
    micro_batches,
    loss_sum,
):
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.progress = make_progress()
    instance.train_dataset = [0, 1, 2]
    instance.training_config = {"epochs": 2}

    progress = make_progress()
    progress.update(
        {
            "epoch": epoch,
            "epochs_completed": completed,
            "epoch_token_count": token_count,
            "epoch_micro_batches": micro_batches,
            "epoch_loss_sum": loss_sum,
        }
    )
    sampler_state = {
        "dataset_size": 3,
        "epoch": sampler_epoch,
        "cursor": cursor,
    }

    instance._validate_resume_progress(progress, sampler_state)


@pytest.mark.parametrize(
    ("epoch", "completed", "sampler_epoch", "cursor"),
    [
        (0, 1, 0, 0),
        (1, 0, 1, 0),
        (1, 1, 0, 1),
        (2, 2, 2, 0),
        (2, 1, 0, 3),
    ],
)
def test_resume_progress_rejects_inconsistent_epoch_states(
    epoch,
    completed,
    sampler_epoch,
    cursor,
):
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.progress = make_progress()
    instance.train_dataset = [0, 1, 2]
    instance.training_config = {"epochs": 2}

    progress = make_progress()
    progress["epoch"] = epoch
    progress["epochs_completed"] = completed
    sampler_state = {
        "dataset_size": 3,
        "epoch": sampler_epoch,
        "cursor": cursor,
    }

    with pytest.raises(ValueError, match="inconsistent|does not match|after training"):
        instance._validate_resume_progress(progress, sampler_state)


def test_resume_progress_rejects_invalid_sampler_dataset_size_type():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.progress = make_progress()
    instance.train_dataset = [0, 1, 2]
    instance.training_config = {"epochs": 2}

    sampler_state = {
        "dataset_size": True,
        "epoch": 0,
        "cursor": 0,
    }

    with pytest.raises(TypeError, match="dataset size"):
        instance._validate_resume_progress(make_progress(), sampler_state)


def test_save_checkpoint_refuses_pending_accumulation():
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.learning = SimpleNamespace(_accumulation_micro_batches=1)

    with pytest.raises(RuntimeError, match="gradient accumulation"):
        instance._save_checkpoint()


def test_save_checkpoint_uses_checkpoint_manager(tmp_path, monkeypatch):
    instance = PretrainingTrainer.__new__(PretrainingTrainer)
    instance.learning = SimpleNamespace(_accumulation_micro_batches=0)
    instance.progress = make_progress()
    instance.checkpoint_dir = tmp_path
    instance.model = object()
    instance.optimizer = object()
    instance.scheduler = object()
    instance.sampler = object()
    instance.identity = {"experiment": "test"}

    captured = {}

    def fake_save(**kwargs):
        captured.update(kwargs)
        return kwargs["path"]

    monkeypatch.setattr(
        trainer_module.SFTCheckpointManager,
        "save",
        fake_save,
    )

    result = instance._save_checkpoint()

    assert result == tmp_path / "step_00000000.pt"
    assert captured["progress"]["gradient_accumulation_pending"] is False
    assert captured["identity"] == instance.identity


def test_validation_returns_token_weighted_loss_and_restores_training_state(
    monkeypatch,
):
    instance = make_validation_trainer(model_training=True)

    def fake_collate(items, pad_token_id):
        return {
            "input_ids": torch.tensor(
                [item["input_ids"] for item in items],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [item["labels"] for item in items],
                dtype=torch.long,
            ),
        }

    monkeypatch.setattr(
        trainer_module,
        "collate_pretraining_batch",
        fake_collate,
    )

    result = instance.validate()

    assert result["tokens"] == 4
    assert result["loss"] >= 0
    assert instance.model.training is True


def test_validation_restores_eval_state():
    instance = make_validation_trainer(model_training=False)

    def fake_collate(items, pad_token_id):
        return {
            "input_ids": torch.tensor(
                [item["input_ids"] for item in items],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [item["labels"] for item in items],
                dtype=torch.long,
            ),
        }

    original = trainer_module.collate_pretraining_batch
    trainer_module.collate_pretraining_batch = fake_collate

    try:
        instance.validate()
    finally:
        trainer_module.collate_pretraining_batch = original

    assert instance.model.training is False


def test_validation_rejects_no_valid_next_token_targets(monkeypatch):
    instance = make_validation_trainer()

    def fake_collate(items, pad_token_id):
        return {
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "labels": torch.tensor([[-100, -100, -100]], dtype=torch.long),
        }

    instance.validation_dataset = [TinyValidationDataset()[0]]

    monkeypatch.setattr(
        trainer_module,
        "collate_pretraining_batch",
        fake_collate,
    )

    with pytest.raises(ValueError, match="no next-token targets"):
        instance.validate()
