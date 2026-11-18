from pathlib import Path

import pytest

import torch
from torch import nn

from core.learning.supervised import SupervisedLearning
from training.checkpoint_manager import SFTCheckpointManager
from training.pretraining.trainer import PretrainingTrainer
from training.sampler import StatefulRandomBatchSampler


class TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size=8, hidden_size=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        return self.output(self.embedding(input_ids))


class SyntheticPretrainingDataset:
    def __init__(self, split, count):
        self.items = []

        for index in range(count):
            tokens = [
                1 + (index % 3),
                2 + (index % 3),
                3 + (index % 3),
                4 + (index % 3),
            ]

            self.items.append({
                "input_ids": torch.tensor(tokens, dtype=torch.long),
                "labels": torch.tensor(tokens, dtype=torch.long),
                "document_id": f"synthetic-{split}-{index}",
                "source_id": "synthetic-approved-test-source",
                "split": split,
                "window_id": 0,
                "token_start": 0,
                "token_end": len(tokens),
            })

    def __getitem__(self, index):
        return self.items[index]

    def __len__(self):
        return len(self.items)


def make_trainer(checkpoint_dir):
    trainer = PretrainingTrainer.__new__(PretrainingTrainer)

    trainer.device = torch.device("cpu")
    trainer.model = TinyLanguageModel()
    trainer.optimizer = torch.optim.AdamW(
        trainer.model.parameters(),
        lr=0.001,
        weight_decay=0.0,
    )
    trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        trainer.optimizer,
        T_max=4,
    )

    trainer.train_dataset = SyntheticPretrainingDataset("train", 4)
    trainer.validation_dataset = SyntheticPretrainingDataset(
        "validation", 2
    )

    trainer.tokenizer = type(
        "SyntheticTokenizer",
        (),
        {"pad_token_id": 0},
    )()

    trainer.training_config = {
        "epochs": 1,
        "gradient_accumulation_steps": 1,
        "checkpoint_interval_optimizer_steps": 1,
    }
    trainer.validation_config = {"batch_size": 2}

    trainer.sampler = StatefulRandomBatchSampler(
        dataset_size=len(trainer.train_dataset),
        batch_size=2,
        seed=1234,
    )

    trainer.learning = SupervisedLearning(
        gradient_accumulation_steps=1,
        mixed_precision="none",
        gradient_clip=1.0,
    )

    trainer.checkpoint_dir = Path(checkpoint_dir)
    trainer.identity = {
        "experiment": "synthetic-pretraining-integration-test",
        "model": "tiny-language-model",
        "dataset": "synthetic-only",
    }

    trainer.progress = {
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

    trainer._move_batch = lambda batch: {
        key: value.to(trainer.device)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }

    return trainer


def test_synthetic_pretraining_interruption_checkpoint_and_resume(
    tmp_path,
):
    checkpoint_dir = tmp_path / "checkpoints"

    first = make_trainer(checkpoint_dir)

    original_save = first._save_checkpoint
    interruption = {"triggered": False}

    def save_then_interrupt(suffix=None):
        result = original_save(suffix=suffix)

        if suffix is None and not interruption["triggered"]:
            interruption["triggered"] = True
            raise RuntimeError("Simulated process interruption.")

        return result

    first._save_checkpoint = save_then_interrupt

    try:
        first.run(resume=False)
    except RuntimeError as error:
        assert str(error) == "Simulated process interruption."
    else:
        raise AssertionError("The simulated interruption did not occur.")

    assert interruption["triggered"] is True

    saved_checkpoints = list(checkpoint_dir.glob("*.pt"))
    assert len(saved_checkpoints) == 1
    assert saved_checkpoints[0].name == "step_00000001.pt"

    saved_state = torch.load(
        saved_checkpoints[0],
        map_location="cpu",
        weights_only=True,
    )

    assert saved_state["progress"]["optimizer_step"] == 1
    assert saved_state["progress"]["epoch"] == 1
    assert saved_state["sampler_state"]["cursor"] == 2

    resumed = make_trainer(checkpoint_dir)

    result = resumed.run(resume=True)

    assert result["status"] == "completed"
    assert result["resumed"] is True
    assert result["epochs_completed"] == 1
    assert result["optimizer_steps"] == 2
    assert result["training_windows"] == 4
    assert result["validation_windows"] == 2

    assert resumed.progress["epochs_completed"] == 1
    assert resumed.progress["optimizer_step"] == 2
    assert resumed.progress["epoch_token_count"] == 0
    assert resumed.progress["epoch_micro_batches"] == 0
    assert resumed.learning._accumulation_micro_batches == 0

    final_checkpoints = list(checkpoint_dir.glob("epoch_01_step_*.pt"))
    assert len(final_checkpoints) == 1

    final_state = torch.load(
        final_checkpoints[0],
        map_location="cpu",
        weights_only=True,
    )

    assert final_state["progress"]["optimizer_step"] == 2
    assert final_state["progress"]["epochs_completed"] == 1
    assert final_state["sampler_state"]["cursor"] == 4

    assert SFTCheckpointManager.identity_fingerprint(
        final_state["identity"]
    ) == SFTCheckpointManager.identity_fingerprint(resumed.identity)


def test_resume_refuses_unusable_or_foreign_checkpoints(tmp_path):
    corrupt_dir = tmp_path / "corrupt"
    corrupt = make_trainer(corrupt_dir)
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "step_00000001.pt").write_bytes(b"not a checkpoint")

    with pytest.raises(RuntimeError, match="Refusing to start fresh"):
        corrupt.resume_if_available()

    foreign_dir = tmp_path / "foreign"
    current = make_trainer(foreign_dir)
    foreign = make_trainer(foreign_dir)
    foreign.identity = {
        "experiment": "different-experiment",
        "model": "tiny-language-model",
        "dataset": "different-dataset",
    }
    foreign._save_checkpoint()

    with pytest.raises(RuntimeError, match="Refusing to start fresh"):
        current.resume_if_available()


def test_resume_returns_false_when_no_checkpoint_exists(tmp_path):
    trainer = make_trainer(tmp_path / "empty")

    assert trainer.resume_if_available() is False
    assert trainer.progress["optimizer_step"] == 0
    assert trainer.progress["epochs_completed"] == 0


def test_run_flushes_final_partial_gradient_accumulation(tmp_path):
    trainer = make_trainer(tmp_path / "partial")

    trainer.training_config["gradient_accumulation_steps"] = 3
    trainer.learning = SupervisedLearning(
        gradient_accumulation_steps=3,
        mixed_precision="none",
        gradient_clip=1.0,
    )

    result = trainer.run(resume=False)

    assert result["status"] == "completed"
    assert result["optimizer_steps"] == 1
    assert trainer.progress["epochs_completed"] == 1
    assert trainer.learning._accumulation_micro_batches == 0
    assert trainer.learning._accumulation_tokens == 0

    checkpoints = list(
        (tmp_path / "partial").glob("epoch_01_step_*.pt")
    )
    assert len(checkpoints) == 1

    saved = torch.load(
        checkpoints[0],
        map_location="cpu",
        weights_only=True,
    )
    assert saved["progress"]["optimizer_step"] == 1
    assert saved["progress"]["epochs_completed"] == 1
