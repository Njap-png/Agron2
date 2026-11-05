import csv

import pytest

from core.learning.gan_advanced_evaluation_history import (
    GANAdvancedEvaluationHistoryExporter,
)


def make_evaluation(epoch=1):
    return {
        "epoch": epoch,
        "frechet_feature_distance": 2.5,
    }


def test_export_creates_csv(tmp_path):
    path = tmp_path / "advanced.csv"

    result = GANAdvancedEvaluationHistoryExporter.export(
        [make_evaluation()],
        path,
    )

    assert result == path

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["epoch"] == "1"
    assert float(rows[0]["frechet_feature_distance"]) == pytest.approx(2.5)


def test_export_supports_multiple_evaluations(tmp_path):
    path = tmp_path / "advanced.csv"

    GANAdvancedEvaluationHistoryExporter.export(
        [make_evaluation(1), make_evaluation(2)],
        path,
    )

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2


def test_export_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "advanced.csv"

    GANAdvancedEvaluationHistoryExporter.export([make_evaluation()], path)

    assert path.is_file()


def test_export_rejects_non_list():
    with pytest.raises(TypeError):
        GANAdvancedEvaluationHistoryExporter.export(
            make_evaluation(),
            "advanced.csv",
        )


def test_export_rejects_empty_list():
    with pytest.raises(ValueError):
        GANAdvancedEvaluationHistoryExporter.export([], "advanced.csv")


def test_export_rejects_missing_metric(tmp_path):
    evaluation = {"epoch": 1}

    with pytest.raises(ValueError):
        GANAdvancedEvaluationHistoryExporter.export(
            [evaluation],
            tmp_path / "advanced.csv",
        )


@pytest.mark.parametrize("value", [True, "2.5", None])
def test_export_rejects_non_numeric_distance(tmp_path, value):
    evaluation = make_evaluation()
    evaluation["frechet_feature_distance"] = value

    with pytest.raises(TypeError):
        GANAdvancedEvaluationHistoryExporter.export(
            [evaluation],
            tmp_path / "advanced.csv",
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_export_rejects_non_finite_distance(tmp_path, value):
    evaluation = make_evaluation()
    evaluation["frechet_feature_distance"] = value

    with pytest.raises(ValueError):
        GANAdvancedEvaluationHistoryExporter.export(
            [evaluation],
            tmp_path / "advanced.csv",
        )


def test_export_rejects_negative_distance(tmp_path):
    evaluation = make_evaluation()
    evaluation["frechet_feature_distance"] = -1.0

    with pytest.raises(ValueError):
        GANAdvancedEvaluationHistoryExporter.export(
            [evaluation],
            tmp_path / "advanced.csv",
        )


@pytest.mark.parametrize("epoch", [0, -1, 1.5, True])
def test_export_rejects_invalid_epoch(tmp_path, epoch):
    with pytest.raises((ValueError, TypeError)):
        GANAdvancedEvaluationHistoryExporter.export(
            [make_evaluation(epoch)],
            tmp_path / "advanced.csv",
        )


def test_export_does_not_create_file_for_invalid_records(tmp_path):
    path = tmp_path / "advanced.csv"
    evaluation = make_evaluation()
    evaluation["frechet_feature_distance"] = float("nan")

    with pytest.raises(ValueError):
        GANAdvancedEvaluationHistoryExporter.export([evaluation], path)

    assert not path.exists()
