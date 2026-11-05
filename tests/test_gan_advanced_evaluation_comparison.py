import csv

import pytest

from core.learning.gan_experiments import GANExperimentComparator


def create_advanced_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["epoch", "frechet_feature_distance"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return path


def test_compare_advanced_evaluations_returns_final_and_best_metrics(tmp_path):
    first = create_advanced_csv(
        tmp_path / "first.csv",
        [
            {"epoch": 1, "frechet_feature_distance": 0.8},
            {"epoch": 2, "frechet_feature_distance": 0.4},
            {"epoch": 3, "frechet_feature_distance": 0.6},
        ],
    )
    second = create_advanced_csv(
        tmp_path / "second.csv",
        [
            {"epoch": 1, "frechet_feature_distance": 0.9},
            {"epoch": 2, "frechet_feature_distance": 0.7},
        ],
    )

    results = GANExperimentComparator.compare_advanced_evaluations({
        "first": first,
        "second": second,
    })

    assert results["first"]["evaluation_count"] == 3
    assert results["first"]["final_epoch"] == 3
    assert results["first"]["final_frechet_feature_distance"] == 0.6
    assert results["first"]["best_frechet_feature_distance"] == 0.4
    assert results["second"]["best_frechet_feature_distance"] == 0.7


def test_compare_advanced_evaluations_rejects_non_mapping():
    with pytest.raises(TypeError):
        GANExperimentComparator.compare_advanced_evaluations([])


def test_compare_advanced_evaluations_requires_two_experiments():
    with pytest.raises(ValueError):
        GANExperimentComparator.compare_advanced_evaluations({
            "first": "first.csv",
        })


def test_compare_advanced_evaluations_rejects_invalid_experiment_name(tmp_path):
    first = create_advanced_csv(
        tmp_path / "first.csv",
        [{"epoch": 1, "frechet_feature_distance": 0.5}],
    )
    second = create_advanced_csv(
        tmp_path / "second.csv",
        [{"epoch": 1, "frechet_feature_distance": 0.6}],
    )

    with pytest.raises(ValueError):
        GANExperimentComparator.compare_advanced_evaluations({
            "": first,
            "second": second,
        })


def test_compare_advanced_evaluations_rejects_invalid_csv(tmp_path):
    first = tmp_path / "invalid.csv"
    first.write_text(
        "epoch,other_metric\n1,0.5\n",
        encoding="utf-8",
    )
    second = create_advanced_csv(
        tmp_path / "second.csv",
        [{"epoch": 1, "frechet_feature_distance": 0.6}],
    )

    with pytest.raises(ValueError):
        GANExperimentComparator.compare_advanced_evaluations({
            "first": first,
            "second": second,
        })

def test_advanced_evaluation_rankings_sort_final_and_best_distances():
    results = {
        "first": {
            "final_frechet_feature_distance": 0.6,
            "best_frechet_feature_distance": 0.3,
        },
        "second": {
            "final_frechet_feature_distance": 0.2,
            "best_frechet_feature_distance": 0.4,
        },
        "third": {
            "final_frechet_feature_distance": 0.4,
            "best_frechet_feature_distance": 0.1,
        },
    }

    rankings = GANExperimentComparator.advanced_evaluation_rankings(results)

    assert rankings["final_distance"] == ["second", "third", "first"]
    assert rankings["best_distance"] == ["third", "first", "second"]


def test_advanced_evaluation_rankings_reject_non_mapping():
    with pytest.raises(ValueError):
        GANExperimentComparator.advanced_evaluation_rankings([])


def test_advanced_evaluation_rankings_require_two_results():
    with pytest.raises(ValueError):
        GANExperimentComparator.advanced_evaluation_rankings({
            "first": {
                "final_frechet_feature_distance": 0.2,
                "best_frechet_feature_distance": 0.1,
            },
        })


def test_advanced_evaluation_rankings_reject_incomplete_results():
    with pytest.raises(ValueError):
        GANExperimentComparator.advanced_evaluation_rankings({
            "first": {},
            "second": {},
        })


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True])
def test_advanced_evaluation_rankings_reject_invalid_distances(value):
    results = {
        "first": {
            "final_frechet_feature_distance": value,
            "best_frechet_feature_distance": 0.1,
        },
        "second": {
            "final_frechet_feature_distance": 0.2,
            "best_frechet_feature_distance": 0.1,
        },
    }

    with pytest.raises(ValueError):
        GANExperimentComparator.advanced_evaluation_rankings(results)
