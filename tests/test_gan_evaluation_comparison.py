import csv

import pytest

from core.learning.gan_experiments import GANExperimentComparator


EVALUATION_FIELDS = [
    "epoch",
    "real_score_mean",
    "fake_score_mean",
    "real_accuracy",
    "fake_accuracy",
    "discriminator_accuracy",
    "feature_mean_l2_distance",
    "feature_std_l2_distance",
    "real_feature_std_mean",
    "fake_feature_std_mean",
    "feature_diversity_ratio",
]


def make_evaluation(epoch=1, mean_distance=0.2, std_distance=0.3,
                    diversity_ratio=0.9):
    return {
        "epoch": epoch,
        "real_score_mean": 0.8,
        "fake_score_mean": 0.3,
        "real_accuracy": 0.9,
        "fake_accuracy": 0.7,
        "discriminator_accuracy": 0.8,
        "feature_mean_l2_distance": mean_distance,
        "feature_std_l2_distance": std_distance,
        "real_feature_std_mean": 1.0,
        "fake_feature_std_mean": 0.9,
        "feature_diversity_ratio": diversity_ratio,
    }


def create_evaluation_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EVALUATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_compare_evaluations_reads_final_metrics(tmp_path):
    first = create_evaluation_csv(
        tmp_path / "first.csv",
        [make_evaluation(1), make_evaluation(2, 0.15, 0.25, 0.95)],
    )
    second = create_evaluation_csv(
        tmp_path / "second.csv",
        [make_evaluation(1), make_evaluation(2, 0.4, 0.5, 0.6)],
    )

    results = GANExperimentComparator.compare_evaluations({
        "first": first,
        "second": second,
    })

    assert results["first"]["evaluation_count"] == 2
    assert results["first"]["final_epoch"] == 2
    assert results["first"]["final_feature_mean_l2_distance"] == 0.15
    assert results["second"]["final_feature_diversity_ratio"] == 0.6


def test_compare_evaluations_rejects_non_mapping():
    with pytest.raises(TypeError):
        GANExperimentComparator.compare_evaluations([])


def test_compare_evaluations_requires_two_experiments():
    with pytest.raises(ValueError):
        GANExperimentComparator.compare_evaluations({"one": "one.csv"})


def test_compare_evaluations_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        GANExperimentComparator.compare_evaluations({
            "first": tmp_path / "missing1.csv",
            "second": tmp_path / "missing2.csv",
        })


def test_compare_evaluations_rejects_missing_columns(tmp_path):
    first = tmp_path / "first.csv"
    first.write_text("epoch,real_score_mean\n1,0.8\n", encoding="utf-8")
    second = create_evaluation_csv(
        tmp_path / "second.csv",
        [make_evaluation()],
    )

    with pytest.raises(ValueError):
        GANExperimentComparator.compare_evaluations({
            "first": first,
            "second": second,
        })


def test_compare_evaluations_rejects_empty_history(tmp_path):
    first = create_evaluation_csv(tmp_path / "first.csv", [])
    second = create_evaluation_csv(
        tmp_path / "second.csv",
        [make_evaluation()],
    )

    with pytest.raises(ValueError):
        GANExperimentComparator.compare_evaluations({
            "first": first,
            "second": second,
        })


@pytest.mark.parametrize("epoch", [0, -1, 1.5, "invalid"])
def test_compare_evaluations_rejects_invalid_epoch(tmp_path, epoch):
    first = create_evaluation_csv(
        tmp_path / "first.csv",
        [make_evaluation(epoch)],
    )
    second = create_evaluation_csv(
        tmp_path / "second.csv",
        [make_evaluation()],
    )

    with pytest.raises(ValueError):
        GANExperimentComparator.compare_evaluations({
            "first": first,
            "second": second,
        })


@pytest.mark.parametrize(
    "field,value",
    [
        ("real_score_mean", 1.2),
        ("fake_score_mean", -0.1),
        ("real_accuracy", 1.1),
        ("fake_accuracy", -0.1),
        ("discriminator_accuracy", 1.5),
        ("feature_mean_l2_distance", -0.1),
        ("feature_std_l2_distance", -0.1),
        ("real_feature_std_mean", -0.1),
        ("fake_feature_std_mean", -0.1),
        ("feature_diversity_ratio", -0.1),
    ],
)
def test_compare_evaluations_rejects_out_of_range_metrics(
    tmp_path, field, value
):
    evaluation = make_evaluation()
    evaluation[field] = value

    first = create_evaluation_csv(
        tmp_path / "first.csv",
        [evaluation],
    )
    second = create_evaluation_csv(
        tmp_path / "second.csv",
        [make_evaluation()],
    )

    with pytest.raises(ValueError):
        GANExperimentComparator.compare_evaluations({
            "first": first,
            "second": second,
        })


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "invalid"])
def test_compare_evaluations_rejects_non_finite_or_invalid_values(
    tmp_path, value
):
    evaluation = make_evaluation()
    evaluation["feature_mean_l2_distance"] = value

    first = create_evaluation_csv(
        tmp_path / "first.csv",
        [evaluation],
    )
    second = create_evaluation_csv(
        tmp_path / "second.csv",
        [make_evaluation()],
    )

    with pytest.raises(ValueError):
        GANExperimentComparator.compare_evaluations({
            "first": first,
            "second": second,
        })


def test_evaluation_rankings_sort_distances_and_diversity(tmp_path):
    first = create_evaluation_csv(
        tmp_path / "first.csv",
        [make_evaluation(1, 0.2, 0.4, 0.7)],
    )
    second = create_evaluation_csv(
        tmp_path / "second.csv",
        [make_evaluation(1, 0.1, 0.3, 1.05)],
    )
    third = create_evaluation_csv(
        tmp_path / "third.csv",
        [make_evaluation(1, 0.3, 0.2, 0.95)],
    )

    results = GANExperimentComparator.compare_evaluations({
        "first": first,
        "second": second,
        "third": third,
    })

    rankings = GANExperimentComparator.evaluation_rankings(results)

    assert rankings["feature_mean_distance"] == [
        "second", "first", "third"
    ]
    assert rankings["feature_std_distance"] == [
        "third", "second", "first"
    ]
    assert rankings["diversity_ratio_closeness"] == [
        "second", "third", "first"
    ]


def test_evaluation_rankings_reject_fewer_than_two_results():
    with pytest.raises(ValueError):
        GANExperimentComparator.evaluation_rankings({"one": {}})


def test_evaluation_rankings_reject_incomplete_results():
    with pytest.raises(ValueError):
        GANExperimentComparator.evaluation_rankings({
            "first": {},
            "second": {},
        })


def test_evaluation_rankings_reject_negative_metric():
    with pytest.raises(ValueError):
        GANExperimentComparator.evaluation_rankings({
            "first": {
                "final_feature_mean_l2_distance": -1.0,
                "final_feature_std_l2_distance": 0.2,
                "final_feature_diversity_ratio": 1.0,
            },
            "second": {
                "final_feature_mean_l2_distance": 0.1,
                "final_feature_std_l2_distance": 0.2,
                "final_feature_diversity_ratio": 1.0,
            },
        })
