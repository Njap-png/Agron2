import copy

import pytest
import torch

from core.learning.schedulers import (
    LearningRateSchedulerAlgorithm,
    WarmupScheduler,
)


def make_optimizer(learning_rates=(0.1,)):
    parameters = [
        torch.nn.Parameter(torch.ones(2))
        for _ in learning_rates
    ]
    groups = [
        {"params": [parameter], "lr": learning_rate}
        for parameter, learning_rate in zip(parameters, learning_rates)
    ]
    return torch.optim.SGD(groups, lr=0.1)


def test_warmup_increases_learning_rate_linearly():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(
        optimizer,
        warmup_steps=4,
        start_factor=0.2,
    )

    assert scheduler.get_last_lr() == pytest.approx([0.02])

    expected_rates = [0.04, 0.06, 0.08, 0.1]
    for expected in expected_rates:
        scheduler.step()
        assert scheduler.get_last_lr() == pytest.approx([expected])

    assert scheduler.finished is True


def test_warmup_without_following_scheduler_holds_base_rate():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(
        optimizer,
        warmup_steps=2,
        start_factor=0.5,
    )

    scheduler.step()
    scheduler.step()
    scheduler.step()

    assert scheduler.get_last_lr() == pytest.approx([0.1])


def test_warmup_hands_control_to_step_scheduler():
    optimizer = make_optimizer()
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {
            "scheduler": "step",
            "step_size": 1,
            "gamma": 0.5,
            "warmup_steps": 2,
            "warmup_start_factor": 0.1,
        },
    )

    assert isinstance(scheduler, WarmupScheduler)

    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.055])

    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.1])

    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.05])


def test_warmup_supports_multiple_optimizer_groups():
    optimizer = make_optimizer((0.1, 0.2))
    scheduler = WarmupScheduler(
        optimizer,
        warmup_steps=2,
        start_factor=0.5,
    )

    assert scheduler.get_last_lr() == pytest.approx([0.05, 0.1])

    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.075, 0.15])

    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.1, 0.2])


def test_warmup_can_run_without_a_following_scheduler():
    optimizer = make_optimizer()
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {
            "scheduler": "none",
            "warmup_steps": 3,
            "warmup_start_factor": 0.1,
        },
    )

    assert isinstance(scheduler, WarmupScheduler)
    assert scheduler.after_scheduler is None


def test_none_scheduler_requires_positive_warmup():
    optimizer = make_optimizer()

    with pytest.raises(ValueError, match="positive warmup_steps"):
        LearningRateSchedulerAlgorithm().build(
            optimizer,
            {"scheduler": "none"},
        )


@pytest.mark.parametrize("scheduler_name", [
    "step",
    "exponential",
    "cosine",
    "plateau",
])
def test_existing_schedulers_can_be_combined_with_warmup(scheduler_name):
    optimizer = make_optimizer()
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {
            "scheduler": scheduler_name,
            "warmup_steps": 2,
        },
    )

    assert isinstance(scheduler, WarmupScheduler)
    assert scheduler.after_scheduler is not None


def test_plateau_scheduler_requires_metrics_after_warmup():
    optimizer = make_optimizer()
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {
            "scheduler": "plateau",
            "warmup_steps": 1,
        },
    )

    scheduler.step()

    with pytest.raises(ValueError, match="metrics must be provided"):
        scheduler.step()


def test_plateau_scheduler_accepts_metrics_after_warmup():
    optimizer = make_optimizer()
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {
            "scheduler": "plateau",
            "warmup_steps": 1,
        },
    )

    scheduler.step()
    scheduler.step(metrics=0.5)

    assert scheduler.finished is True


def test_warmup_state_restores_progress():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(
        optimizer,
        warmup_steps=4,
        start_factor=0.2,
    )

    optimizer.step()
    scheduler.step()
    optimizer.step()
    scheduler.step()
    saved_state = copy.deepcopy(scheduler.state_dict())

    restored_optimizer = make_optimizer()
    restored = WarmupScheduler(
        restored_optimizer,
        warmup_steps=4,
        start_factor=0.2,
    )
    restored.load_state_dict(saved_state)

    assert restored.last_epoch == scheduler.last_epoch
    assert restored.finished == scheduler.finished
    assert restored.get_last_lr() == pytest.approx(
        scheduler.get_last_lr()
    )

    optimizer.step()
    scheduler.step()
    restored_optimizer.step()
    restored.step()

    assert restored.get_last_lr() == pytest.approx(
        scheduler.get_last_lr()
    )


def test_warmup_state_restores_underlying_scheduler():
    optimizer = make_optimizer()
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {
            "scheduler": "step",
            "step_size": 1,
            "gamma": 0.5,
            "warmup_steps": 1,
        },
    )

    optimizer.step()
    scheduler.step()
    optimizer.step()
    scheduler.step()
    saved_state = copy.deepcopy(scheduler.state_dict())

    restored_optimizer = make_optimizer()
    restored = LearningRateSchedulerAlgorithm().build(
        restored_optimizer,
        {
            "scheduler": "step",
            "step_size": 1,
            "gamma": 0.5,
            "warmup_steps": 1,
        },
    )
    restored.load_state_dict(saved_state)

    assert restored.get_last_lr() == pytest.approx(
        scheduler.get_last_lr()
    )

    optimizer.step()
    scheduler.step()
    restored_optimizer.step()
    restored.step()

    assert restored.get_last_lr() == pytest.approx(
        scheduler.get_last_lr()
    )


@pytest.mark.parametrize("warmup_steps", [0, -1])
def test_warmup_rejects_non_positive_step_counts(warmup_steps):
    optimizer = make_optimizer()

    with pytest.raises(ValueError, match="positive"):
        WarmupScheduler(optimizer, warmup_steps=warmup_steps)


@pytest.mark.parametrize("warmup_steps", [True, 1.5, "3"])
def test_warmup_rejects_non_integer_step_counts(warmup_steps):
    optimizer = make_optimizer()

    with pytest.raises(TypeError, match="integer"):
        WarmupScheduler(optimizer, warmup_steps=warmup_steps)


@pytest.mark.parametrize("start_factor", [0, -0.1, 1.1, float("nan")])
def test_warmup_rejects_invalid_start_factors(start_factor):
    optimizer = make_optimizer()

    with pytest.raises(ValueError, match="start_factor"):
        WarmupScheduler(
            optimizer,
            warmup_steps=2,
            start_factor=start_factor,
        )


@pytest.mark.parametrize("start_factor", [True, "0.1", None])
def test_warmup_rejects_non_numeric_start_factors(start_factor):
    optimizer = make_optimizer()

    with pytest.raises(TypeError, match="number"):
        WarmupScheduler(
            optimizer,
            warmup_steps=2,
            start_factor=start_factor,
        )


def test_warmup_rejects_invalid_optimizer():
    with pytest.raises(TypeError, match="PyTorch Optimizer"):
        WarmupScheduler(object(), warmup_steps=2)


def test_warmup_rejects_incompatible_saved_configuration():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(optimizer, warmup_steps=3)
    state = scheduler.state_dict()
    state["warmup_steps"] = 4

    with pytest.raises(ValueError, match="warmup_steps"):
        scheduler.load_state_dict(state)


def test_warmup_rejects_wrong_number_of_saved_learning_rates():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(optimizer, warmup_steps=3)
    state = scheduler.state_dict()
    state["last_lr"] = [0.1, 0.2]

    with pytest.raises(ValueError, match="Saved learning rates"):
        scheduler.load_state_dict(state)


def test_warmup_rejects_non_dictionary_state():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(optimizer, warmup_steps=3)

    with pytest.raises(TypeError, match="dictionary"):
        scheduler.load_state_dict(None)


def test_warmup_rejects_non_finite_saved_base_learning_rate():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(optimizer, warmup_steps=3)
    state = copy.deepcopy(scheduler.state_dict())
    state["base_lrs"] = [float("nan")]

    with pytest.raises(ValueError, match="base learning rates"):
        scheduler.load_state_dict(state)


def test_warmup_rejects_non_finite_saved_current_learning_rate():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(optimizer, warmup_steps=3)
    state = copy.deepcopy(scheduler.state_dict())
    state["last_lr"] = [float("inf")]

    with pytest.raises(ValueError, match="learning rates"):
        scheduler.load_state_dict(state)


def test_warmup_rejects_inconsistent_finished_state():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(optimizer, warmup_steps=3)
    state = copy.deepcopy(scheduler.state_dict())
    state["last_epoch"] = 3
    state["finished"] = False

    with pytest.raises(ValueError, match="finished"):
        scheduler.load_state_dict(state)


def test_warmup_rejects_non_numeric_saved_learning_rate():
    optimizer = make_optimizer()
    scheduler = WarmupScheduler(optimizer, warmup_steps=3)
    state = copy.deepcopy(scheduler.state_dict())
    state["base_lrs"] = ["invalid"]

    with pytest.raises(ValueError, match="base learning rates"):
        scheduler.load_state_dict(state)

@pytest.mark.parametrize(
    "learning_rate",
    [-0.1, float("nan"), float("inf"), float("-inf")],
)
def test_warmup_rejects_invalid_optimizer_base_learning_rates(learning_rate):
    optimizer = make_optimizer((learning_rate,))

    with pytest.raises(ValueError, match="base learning rates"):
        WarmupScheduler(optimizer, warmup_steps=2)


def test_warmup_accepts_zero_optimizer_base_learning_rate():
    optimizer = make_optimizer((0.0,))
    scheduler = WarmupScheduler(optimizer, warmup_steps=2)

    assert scheduler.get_last_lr() == [0.0]


def test_failed_underlying_scheduler_restore_rolls_back(monkeypatch):
    optimizer = make_optimizer()
    scheduler = LearningRateSchedulerAlgorithm().build(
        optimizer,
        {
            "scheduler": "step",
            "step_size": 1,
            "gamma": 0.5,
            "warmup_steps": 1,
        },
    )

    optimizer.step()
    scheduler.step()

    saved_state = copy.deepcopy(scheduler.state_dict())
    previous_after_state = copy.deepcopy(
        scheduler.after_scheduler.state_dict()
    )
    previous_last_lr = scheduler.get_last_lr()
    previous_epoch = scheduler.last_epoch
    previous_finished = scheduler.finished

    original_load = scheduler.after_scheduler.load_state_dict
    calls = 0

    def partially_fail_once(state):
        nonlocal calls
        calls += 1
        original_load(state)
        if calls == 1:
            raise RuntimeError("simulated partial restore failure")

    monkeypatch.setattr(
        scheduler.after_scheduler,
        "load_state_dict",
        partially_fail_once,
    )

    with pytest.raises(RuntimeError, match="simulated partial restore failure"):
        scheduler.load_state_dict(saved_state)

    assert calls == 2
    restored_after_state = scheduler.after_scheduler.state_dict()
    restored_after_state.pop("load_state_dict", None)
    assert restored_after_state == previous_after_state
    assert scheduler.get_last_lr() == previous_last_lr
    assert scheduler.last_epoch == previous_epoch
    assert scheduler.finished == previous_finished
    assert [
        group["lr"] for group in optimizer.param_groups
    ] == pytest.approx(previous_last_lr)

