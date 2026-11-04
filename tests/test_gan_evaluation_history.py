import csv

import pytest

from core.learning.gan_evaluation_history import (
    GANEvaluationHistoryExporter,
)


def make_evaluation(epoch=1):
    return {
        "epoch": epoch,
        "real_score_mean": 0.8,
        "fake_score_mean": 0.3,
        "real_accuracy": 0.9,
        "fake_accuracy": 0.7,
        "discriminator_accuracy": 0.8,
        "feature_mean_l2_distance": 0.2,
        "feature_std_l2_distance": 0.4,
        "real_feature_std_mean": 1.0,
        "fake_feature_std_mean": 0.8,
        "feature_diversity_ratio": 0.8,
    }


def test_export_creates_csv_with_header_and_metrics(tmp_path):
    path = tmp_path / "evaluation.csv"

    result = GANEvaluationHistoryExporter.export(
        [make_evaluation()],
        path,
    )

    assert result == path
    assert path.is_file()

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["epoch"] == "1"
    assert float(rows[0]["real_score_mean"]) == pytest.approx(0.8)
    assert float(rows[0]["feature_diversity_ratio"]) == pytest.approx(0.8)


def test_export_supports_multiple_evaluations(tmp_path):
    path = tmp_path / "evaluation.csv"

    GANEvaluationHistoryExporter.export(
        [make_evaluation(1), make_evaluation(2)],
        path,
    )

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert [row["epoch"] for row in rows] == ["1", "2"]


def test_export_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "reports" / "evaluation.csv"

    GANEvaluationHistoryExporter.export([make_evaluation()], path)

    assert path.is_file()


def test_export_replaces_existing_file(tmp_path):
    path = tmp_path / "evaluation.csv"
    path.write_text("old content", encoding="utf-8")

    GANEvaluationHistoryExporter.export(
        [make_evaluation(2)],
        path,
    )

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["epoch"] == "2"


def test_export_rejects_non_list():
    with pytest.raises(TypeError):
        GANEvaluationHistoryExporter.export(
            make_evaluation(),
            "evaluation.csv",
        )


def test_export_rejects_empty_list():
    with pytest.raises(ValueError):
        GANEvaluationHistoryExporter.export([], "evaluation.csv")


def test_export_rejects_invalid_path():
    with pytest.raises(TypeError):
        GANEvaluationHistoryExporter.export(
            [make_evaluation()],
            123,
        )


def test_export_rejects_non_mapping_record(tmp_path):
    with pytest.raises(TypeError):
        GANEvaluationHistoryExporter.export(
            ["invalid"],
            tmp_path / "evaluation.csv",
        )


def test_export_rejects_missing_metric(tmp_path):
    evaluation = make_evaluation()
    del evaluation["real_score_mean"]

    with pytest.raises(ValueError):
        GANEvaluationHistoryExporter.export(
            [evaluation],
            tmp_path / "evaluation.csv",
        )


@pytest.mark.parametrize("epoch", [0, -1, 1.5, True])
def test_export_rejects_invalid_epoch(tmp_path, epoch):
    with pytest.raises((ValueError, TypeError)):
        GANEvaluationHistoryExporter.export(
            [make_evaluation(epoch)],
            tmp_path / "evaluation.csv",
        )


@pytest.mark.parametrize("value", [True, "0.5", None])
def test_export_rejects_non_numeric_metric(tmp_path, value):
    evaluation = make_evaluation()
    evaluation["real_score_mean"] = value

    with pytest.raises(TypeError):
        GANEvaluationHistoryExporter.export(
            [evaluation],
            tmp_path / "evaluation.csv",
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_export_rejects_non_finite_metric(tmp_path, value):
    evaluation = make_evaluation()
    evaluation["real_score_mean"] = value

    with pytest.raises(ValueError):
        GANEvaluationHistoryExporter.export(
            [evaluation],
            tmp_path / "evaluation.csv",
        )


def test_export_does_not_create_file_for_invalid_records(tmp_path):
    path = tmp_path / "evaluation.csv"
    evaluation = make_evaluation()
    del evaluation["fake_score_mean"]

    with pytest.raises(ValueError):
        GANEvaluationHistoryExporter.export([evaluation], path)

    assert not path.exists()
