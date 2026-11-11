import pytest
import torch
from torch import nn

from core.learning.schedulers.learning_rate import LearningRateSchedulerAlgorithm


@pytest.fixture
def optimizer():
    model = nn.Linear(4, 2)
    return torch.optim.AdamW(model.parameters(), lr=0.01)


@pytest.mark.parametrize(
    "scheduler_name",
    ["step", "exponential", "cosine", "plateau"],
)
def test_builds_supported_scheduler(optimizer, scheduler_name):
    algorithm = LearningRateSchedulerAlgorithm()

    scheduler = algorithm.build(
        optimizer,
        {"scheduler": scheduler_name},
    )

    assert isinstance(scheduler, torch.optim.lr_scheduler.LRScheduler) or (
        scheduler_name == "plateau"
        and isinstance(
            scheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau,
        )
    )


def test_step_scheduler_uses_pytorch_step_lr(optimizer):
    algorithm = LearningRateSchedulerAlgorithm()

    scheduler = algorithm.build(
        optimizer,
        {"scheduler": "step", "step_size": 2, "gamma": 0.5},
    )

    assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)


def test_exponential_scheduler_uses_pytorch_exponential_lr(optimizer):
    algorithm = LearningRateSchedulerAlgorithm()

    scheduler = algorithm.build(
        optimizer,
        {"scheduler": "exponential", "gamma": 0.9},
    )

    assert isinstance(scheduler, torch.optim.lr_scheduler.ExponentialLR)


def test_cosine_scheduler_uses_pytorch_cosine_annealing(optimizer):
    algorithm = LearningRateSchedulerAlgorithm()

    scheduler = algorithm.build(
        optimizer,
        {"scheduler": "cosine", "t_max": 10},
    )

    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)


def test_plateau_scheduler_uses_pytorch_reduce_on_plateau(optimizer):
    algorithm = LearningRateSchedulerAlgorithm()

    scheduler = algorithm.build(
        optimizer,
        {"scheduler": "plateau", "patience": 2},
    )

    assert isinstance(
        scheduler,
        torch.optim.lr_scheduler.ReduceLROnPlateau,
    )

@pytest.mark.parametrize(
    "config",
    [
        {"scheduler": "unknown"},
        {"scheduler": ""},
    ],
)
def test_rejects_unsupported_scheduler(optimizer, config):
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        LearningRateSchedulerAlgorithm().build(optimizer, config)


def test_rejects_non_string_scheduler(optimizer):
    with pytest.raises(TypeError, match="scheduler must be a string"):
        LearningRateSchedulerAlgorithm().build(
            optimizer,
            {"scheduler": 123},
        )


def test_rejects_invalid_optimizer():
    with pytest.raises(TypeError, match="PyTorch Optimizer"):
        LearningRateSchedulerAlgorithm().build(
            nn.Linear(4, 2),
            {"scheduler": "step"},
        )


@pytest.mark.parametrize("step_size", [0, -1, 1.5, True])
def test_rejects_invalid_step_size(optimizer, step_size):
    with pytest.raises((TypeError, ValueError)):
        LearningRateSchedulerAlgorithm().build(
            optimizer,
            {"scheduler": "step", "step_size": step_size},
        )


@pytest.mark.parametrize("gamma", [0, -0.1, float("inf"), float("nan")])
def test_rejects_invalid_step_gamma(optimizer, gamma):
    with pytest.raises(ValueError):
        LearningRateSchedulerAlgorithm().build(
            optimizer,
            {"scheduler": "step", "gamma": gamma},
        )


@pytest.mark.parametrize("t_max", [0, -1, 1.5, True])
def test_rejects_invalid_cosine_t_max(optimizer, t_max):
    with pytest.raises((TypeError, ValueError)):
        LearningRateSchedulerAlgorithm().build(
            optimizer,
            {"scheduler": "cosine", "t_max": t_max},
        )


@pytest.mark.parametrize("eta_min", [-0.1, float("inf"), float("nan")])
def test_rejects_invalid_cosine_eta_min(optimizer, eta_min):
    with pytest.raises(ValueError):
        LearningRateSchedulerAlgorithm().build(
            optimizer,
            {"scheduler": "cosine", "eta_min": eta_min},
        )


@pytest.mark.parametrize(
    "config",
    [
        {"scheduler": "plateau", "mode": "invalid"},
        {"scheduler": "plateau", "factor": 1.0},
        {"scheduler": "plateau", "factor": 0.0},
        {"scheduler": "plateau", "patience": -1},
        {"scheduler": "plateau", "threshold_mode": "invalid"},
        {"scheduler": "plateau", "cooldown": -1},
        {"scheduler": "plateau", "threshold": -0.1},
        {"scheduler": "plateau", "min_lr": -0.1},
        {"scheduler": "plateau", "eps": -0.1},
    ],
)
def test_rejects_invalid_plateau_configuration(optimizer, config):
    with pytest.raises((TypeError, ValueError)):
        LearningRateSchedulerAlgorithm().build(optimizer, config)


def test_rejects_plateau_min_lr_with_wrong_group_count(optimizer):
    with pytest.raises(ValueError, match="one value per optimizer"):
        LearningRateSchedulerAlgorithm().build(
            optimizer,
            {"scheduler": "plateau", "min_lr": [0.001, 0.002]},
        )


def test_rejects_boolean_plateau_patience(optimizer):
    with pytest.raises(TypeError, match="patience must be an integer"):
        LearningRateSchedulerAlgorithm().build(
            optimizer,
            {"scheduler": "plateau", "patience": True},
        )

def test_step_scheduler_changes_learning_rate(optimizer):
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {"scheduler": "step", "step_size": 2, "gamma": 0.5},
    )

    initial_lr = optimizer.param_groups[0]["lr"]

    for _ in range(2):
        optimizer.step()
        scheduler.step()

    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        initial_lr * 0.5
    )


def test_exponential_scheduler_changes_learning_rate(optimizer):
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {"scheduler": "exponential", "gamma": 0.9},
    )

    initial_lr = optimizer.param_groups[0]["lr"]

    optimizer.step()
    scheduler.step()

    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        initial_lr * 0.9
    )


def test_cosine_scheduler_changes_learning_rate(optimizer):
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {"scheduler": "cosine", "t_max": 4},
    )

    initial_lr = optimizer.param_groups[0]["lr"]

    for _ in range(2):
        optimizer.step()
        scheduler.step()

    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        initial_lr * 0.5
    )


def test_plateau_scheduler_reduces_learning_rate(optimizer):
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {
            "scheduler": "plateau",
            "factor": 0.5,
            "patience": 0,
            "threshold": 0.0,
        },
    )

    initial_lr = optimizer.param_groups[0]["lr"]

    scheduler.step(1.0)
    scheduler.step(1.0)

    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        initial_lr * 0.5
    )


def test_scheduler_state_can_be_restored(optimizer):
    algorithm = LearningRateSchedulerAlgorithm()

    scheduler = algorithm.build(
        optimizer,
        {"scheduler": "step", "step_size": 2, "gamma": 0.5},
    )

    optimizer.step()
    scheduler.step()

    saved_state = scheduler.state_dict()
    expected_last_epoch = scheduler.last_epoch

    restored_optimizer = torch.optim.AdamW(
        optimizer.param_groups[0]["params"],
        lr=optimizer.param_groups[0]["lr"],
    )
    restored_scheduler = algorithm.build(
        restored_optimizer,
        {"scheduler": "step", "step_size": 2, "gamma": 0.5},
    )
    restored_scheduler.load_state_dict(saved_state)

    assert restored_scheduler.last_epoch == expected_last_epoch
    assert restored_scheduler.state_dict() == saved_state

def test_scheduler_is_exported_from_package():
    from core.learning.schedulers import LearningRateSchedulerAlgorithm as ExportedScheduler

    assert ExportedScheduler is LearningRateSchedulerAlgorithm
