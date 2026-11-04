import pytest

from core.learning.gan_early_stopping import GANEarlyStopping


def evaluation(epoch, mean=0.5, std=0.4, diversity=1.0):
    return {
        "epoch": epoch,
        "feature_mean_l2_distance": mean,
        "feature_std_l2_distance": std,
        "feature_diversity_ratio": diversity,
    }


def test_initial_state():
    stopper = GANEarlyStopping()

    assert stopper.best_value is None
    assert stopper.best_epoch is None
    assert stopper.bad_epochs == 0
    assert stopper.should_stop is False


def test_feature_mean_improvement():
    stopper = GANEarlyStopping(metric="feature_mean")

    first = stopper.update(evaluation(1, mean=0.5))
    second = stopper.update(evaluation(2, mean=0.3))

    assert first["improved"] is True
    assert second["improved"] is True
    assert stopper.best_value == 0.3
    assert stopper.best_epoch == 2


def test_feature_std_improvement():
    stopper = GANEarlyStopping(metric="feature_std")

    stopper.update(evaluation(1, std=0.8))
    result = stopper.update(evaluation(2, std=0.4))

    assert result["improved"] is True
    assert stopper.best_value == 0.4


def test_diversity_prefers_value_closer_to_one():
    stopper = GANEarlyStopping(metric="diversity")

    stopper.update(evaluation(1, diversity=0.5))
    result = stopper.update(evaluation(2, diversity=1.1))

    assert result["improved"] is True
    assert stopper.best_value == 1.1


def test_patience_triggers_stopping():
    stopper = GANEarlyStopping(patience=2)

    stopper.update(evaluation(1, mean=0.2))
    first_bad = stopper.update(evaluation(2, mean=0.3))
    second_bad = stopper.update(evaluation(3, mean=0.4))

    assert first_bad["should_stop"] is False
    assert second_bad["should_stop"] is True
    assert stopper.bad_epochs == 2


def test_improvement_resets_patience():
    stopper = GANEarlyStopping(patience=2)

    stopper.update(evaluation(1, mean=0.5))
    stopper.update(evaluation(2, mean=0.6))

    result = stopper.update(evaluation(3, mean=0.3))

    assert result["improved"] is True
    assert stopper.bad_epochs == 0
    assert stopper.should_stop is False


def test_min_delta_requires_meaningful_improvement():
    stopper = GANEarlyStopping(min_delta=0.1)

    stopper.update(evaluation(1, mean=0.5))
    result = stopper.update(evaluation(2, mean=0.45))

    assert result["improved"] is False
    assert stopper.best_value == 0.5


def test_state_restoration():
    original = GANEarlyStopping(patience=3, min_delta=0.02)
    original.update(evaluation(1, mean=0.5))
    original.update(evaluation(2, mean=0.6))

    restored = GANEarlyStopping()
    restored.load_state_dict(original.state_dict())

    assert restored.state_dict() == original.state_dict()


def test_invalid_metric_rejected():
    with pytest.raises(ValueError):
        GANEarlyStopping(metric="unknown")


def test_invalid_patience_rejected():
    with pytest.raises(ValueError):
        GANEarlyStopping(patience=0)


def test_invalid_min_delta_rejected():
    with pytest.raises(ValueError):
        GANEarlyStopping(min_delta=-0.1)


def test_missing_metric_rejected():
    stopper = GANEarlyStopping()

    with pytest.raises(ValueError):
        stopper.update({"epoch": 1})


def test_invalid_metric_value_rejected():
    stopper = GANEarlyStopping()

    with pytest.raises(ValueError):
        stopper.update(evaluation(1, mean=float("nan")))


def test_invalid_epoch_rejected():
    stopper = GANEarlyStopping()

    with pytest.raises(ValueError):
        stopper.update(evaluation(0))


def test_invalid_restored_state_rejected():
    stopper = GANEarlyStopping()

    with pytest.raises(ValueError):
        stopper.load_state_dict({"invalid": True})
