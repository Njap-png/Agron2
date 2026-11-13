import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from core.learning.supervised import SupervisedLearning
from training.sft_trainer import SFTTrainer


class TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size=8, hidden_size=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        return self.output(self.embedding(input_ids))


class TinyDataset:
    def __init__(self, count=2):
        self.items = [
            {
                "input_ids": [1, 2, 3],
                "labels": [-100, 2, 3],
                "attention_mask": [1, 1, 1],
                "subject": "python",
                "example_id": f"example-{index}",
                "window_id": index,
            }
            for index in range(count)
        ]

    def __getitem__(self, index):
        return self.items[index]

    def __len__(self):
        return len(self.items)


class CountingScheduler:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


class TinyTokenizer:
    pad_token_id = 0


def make_training_trainer(accumulation_steps=2):
    model = TinyLanguageModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    trainer = SimpleNamespace(
        train_dataset=TinyDataset(),
        tokenizer=TinyTokenizer(),
        device=torch.device("cpu"),
        model=model,
        optimizer=optimizer,
        scheduler=CountingScheduler(),
        learning=SupervisedLearning(
            gradient_accumulation_steps=accumulation_steps,
            mixed_precision="none",
        ),
        training_config={
            "checkpoint_interval_optimizer_steps": 100,
        },
        progress={
            "optimizer_step": 0,
            "epoch_loss_sum": 0.0,
            "epoch_token_count": 0,
            "epoch_micro_batches": 0,
            "gradient_accumulation_pending": False,
        },
    )
    trainer._move_batch = lambda batch: SFTTrainer._move_batch(trainer, batch)
    return trainer


def make_validation_trainer(model_training=True):
    model = TinyLanguageModel()
    model.train(model_training)
    return SimpleNamespace(
        model=model,
        validation_dataset=TinyDataset(),
        validation_config={"batch_size": 2},
        tokenizer=TinyTokenizer(),
        device=torch.device("cpu"),
        _move_batch=lambda batch: {
            key: value.to(torch.device("cpu"))
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        },
    )


def test_train_batch_updates_scheduler_only_when_accumulation_completes():
    trainer = make_training_trainer(accumulation_steps=2)

    first = SFTTrainer._train_batch(trainer, [0])

    assert first["optimizer_step"] == 0.0
    assert trainer.progress["optimizer_step"] == 0
    assert trainer.scheduler.steps == 0
    assert trainer.learning._accumulation_micro_batches == 1

    second = SFTTrainer._train_batch(trainer, [1])

    assert second["optimizer_step"] == 1.0
    assert trainer.progress["optimizer_step"] == 1
    assert trainer.scheduler.steps == 1
    assert trainer.learning._accumulation_micro_batches == 0
    assert trainer.progress["epoch_token_count"] == 4
    assert trainer.progress["epoch_micro_batches"] == 2


def test_flush_final_accumulation_advances_scheduler_for_partial_window():
    trainer = make_training_trainer(accumulation_steps=3)
    first = SFTTrainer._train_batch(trainer, [0])
    assert first["optimizer_step"] == 0.0

    flushed = SFTTrainer._flush_final_accumulation(trainer)

    assert flushed["optimizer_step"] == 1.0
    assert trainer.progress["optimizer_step"] == 1
    assert trainer.scheduler.steps == 1
    assert trainer.learning._accumulation_micro_batches == 0


def test_flush_without_pending_accumulation_does_not_advance_scheduler():
    trainer = make_training_trainer(accumulation_steps=2)

    assert SFTTrainer._flush_final_accumulation(trainer) is None
    assert trainer.progress["optimizer_step"] == 0
    assert trainer.scheduler.steps == 0


def test_save_checkpoint_refuses_pending_gradient_accumulation(monkeypatch, tmp_path):
    trainer = SimpleNamespace(
        learning=SimpleNamespace(_accumulation_micro_batches=1),
        progress={"optimizer_step": 0, "gradient_accumulation_pending": True},
        checkpoint_dir=tmp_path,
        model=TinyLanguageModel(),
        optimizer=None,
        scheduler=None,
        sampler=None,
        identity={"experiment": "test"},
    )
    called = False

    def fake_save(**kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(
        "training.sft_trainer.SFTCheckpointManager.save",
        fake_save,
    )

    with pytest.raises(RuntimeError, match="gradient accumulation is pending"):
        SFTTrainer._save_checkpoint(trainer)

    assert called is False


def test_save_checkpoint_clears_pending_flag_and_uses_step_filename(
    monkeypatch, tmp_path
):
    trainer = SimpleNamespace(
        learning=SimpleNamespace(_accumulation_micro_batches=0),
        progress={"optimizer_step": 12, "gradient_accumulation_pending": True},
        checkpoint_dir=tmp_path,
        model=TinyLanguageModel(),
        optimizer=object(),
        scheduler=object(),
        sampler=object(),
        identity={"experiment": "test"},
    )
    captured = {}

    def fake_save(**kwargs):
        captured.update(kwargs)
        return Path(kwargs["path"])

    monkeypatch.setattr(
        "training.sft_trainer.SFTCheckpointManager.save",
        fake_save,
    )

    result = SFTTrainer._save_checkpoint(trainer)

    assert result == tmp_path / "step_00000012.pt"
    assert captured["path"] == result
    assert captured["progress"]["gradient_accumulation_pending"] is False


def test_resume_if_available_restores_valid_progress(monkeypatch):
    progress = {
        "optimizer_step": 7,
        "epochs_completed": 1,
        "epoch": 2,
        "epoch_loss_sum": 0.0,
        "epoch_token_count": 0,
        "epoch_micro_batches": 0,
        "last_validation_loss": 2.5,
        "best_validation_loss": 2.5,
        "gradient_accumulation_pending": False,
    }
    trainer = SimpleNamespace(
        checkpoint_dir=Path("unused"),
        model=object(),
        optimizer=object(),
        scheduler=object(),
        sampler=object(),
        identity={"experiment": "test"},
        progress={key: None for key in progress},
        training_config={"epochs": 3},
    )

    def fake_load_latest(**kwargs):
        assert kwargs["expected_identity"] == trainer.identity
        return copy.deepcopy(progress)

    monkeypatch.setattr(
        "training.sft_trainer.SFTCheckpointManager.load_latest",
        fake_load_latest,
    )

    assert SFTTrainer.resume_if_available(trainer) is True
    assert trainer.progress == progress


def test_resume_if_available_rejects_pending_gradient_accumulation(monkeypatch):
    progress = {
        "optimizer_step": 7,
        "epochs_completed": 1,
        "epoch": 2,
        "epoch_loss_sum": 0.0,
        "epoch_token_count": 0,
        "epoch_micro_batches": 0,
        "last_validation_loss": 2.5,
        "best_validation_loss": 2.5,
        "gradient_accumulation_pending": True,
    }
    trainer = SimpleNamespace(
        checkpoint_dir=Path("unused"),
        model=object(),
        optimizer=object(),
        scheduler=object(),
        sampler=object(),
        identity={"experiment": "test"},
        progress={key: None for key in progress},
        training_config={"epochs": 3},
    )
    monkeypatch.setattr(
        "training.sft_trainer.SFTCheckpointManager.load_latest",
        lambda **kwargs: progress,
    )

    with pytest.raises(ValueError, match="pending gradient accumulation"):
        SFTTrainer.resume_if_available(trainer)


def test_validate_returns_finite_token_weighted_loss_and_restores_training_mode():
    trainer = make_validation_trainer(model_training=True)

    result = SFTTrainer.validate(trainer)

    assert result["tokens"] == 4
    assert result["loss"] > 0
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert trainer.model.training is True


def test_run_without_resume_refuses_existing_checkpoint_files(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "step_00000001.pt").write_bytes(b"test")
    trainer = SimpleNamespace(
        checkpoint_dir=checkpoint_dir,
        training_config={"epochs": 1},
    )

    with pytest.raises(FileExistsError, match="checkpoint files already exist"):
        SFTTrainer.run(trainer, resume=False)


def test_validate_preserves_evaluation_mode():
    trainer = make_validation_trainer(model_training=False)

    result = SFTTrainer.validate(trainer)

    assert result["tokens"] == 4
    assert trainer.model.training is False
