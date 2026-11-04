import pytest
from rich.console import Console

from core.learning.gan_dashboard import GANLiveDashboard


@pytest.fixture
def progress():
    return {
        "epoch": 1,
        "total_epochs": 3,
        "batch": 2,
        "total_batches": 5,
        "generator_loss": 0.6931,
        "discriminator_loss": 0.7124,
        "steps": 2,
        "samples_processed": 8,
        "total_samples": 20,
    }


def test_dashboard_starts_and_updates(progress):
    with GANLiveDashboard(Console()) as dashboard:
        dashboard(progress)
        assert dashboard.last_progress == progress


def test_dashboard_closes_after_context(progress):
    dashboard = GANLiveDashboard(Console())

    with dashboard:
        dashboard(progress)

    assert dashboard.live is None


def test_dashboard_requires_context(progress):
    dashboard = GANLiveDashboard(Console())

    with pytest.raises(RuntimeError):
        dashboard(progress)


def test_dashboard_rejects_missing_fields(progress):
    del progress["generator_loss"]

    with GANLiveDashboard(Console()) as dashboard:
        with pytest.raises(ValueError):
            dashboard(progress)


def test_dashboard_rejects_non_numeric_values(progress):
    progress["generator_loss"] = "invalid"

    with GANLiveDashboard(Console()) as dashboard:
        with pytest.raises(TypeError):
            dashboard(progress)


def test_dashboard_rejects_non_finite_values(progress):
    progress["generator_loss"] = float("nan")

    with GANLiveDashboard(Console()) as dashboard:
        with pytest.raises(ValueError):
            dashboard(progress)


def test_dashboard_rejects_invalid_epoch(progress):
    progress["epoch"] = 4

    with GANLiveDashboard(Console()) as dashboard:
        with pytest.raises(ValueError):
            dashboard(progress)


def test_dashboard_rejects_invalid_batch(progress):
    progress["batch"] = 6

    with GANLiveDashboard(Console()) as dashboard:
        with pytest.raises(ValueError):
            dashboard(progress)


def test_dashboard_rejects_non_mapping():
    with GANLiveDashboard(Console()) as dashboard:
        with pytest.raises(TypeError):
            dashboard("invalid")
