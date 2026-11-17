import json

from training import trainer


def test_run_pretraining_dispatches_to_pretraining_trainer(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"test": True}), encoding="utf-8")

    captured = {}

    class FakeTrainer:
        def __init__(self, config, device=None):
            captured["config"] = config
            captured["device"] = device

        def run(self, resume=True):
            captured["resume"] = resume
            return "pretraining-result"

    monkeypatch.setattr(trainer, "PretrainingTrainer", FakeTrainer)

    result = trainer.run_pretraining(
        config_path,
        device="cpu",
        resume=False,
    )

    assert result == "pretraining-result"
    assert captured == {
        "config": {"test": True},
        "device": "cpu",
        "resume": False,
    }


def test_run_finetuning_dispatches_to_existing_sft_trainer(monkeypatch):
    captured = {}

    def fake_train_sft(config_path, device, resume):
        captured.update({
            "config_path": config_path,
            "device": device,
            "resume": resume,
        })
        return "finetuning-result"

    monkeypatch.setattr(trainer, "train_sft", fake_train_sft)

    result = trainer.run_finetuning(
        "test-config.json",
        device="cpu",
        resume=False,
    )

    assert result == "finetuning-result"
    assert captured == {
        "config_path": "test-config.json",
        "device": "cpu",
        "resume": False,
    }


def test_pretraining_requires_existing_config():
    import pytest

    with pytest.raises(FileNotFoundError):
        trainer.run_pretraining("missing-pretraining-config.json")


def test_unknown_training_mode_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="Unsupported training mode"):
        trainer.run_training("unknown", None)
