import pytest

from evaluation.comparison import compare_evaluation_reports


def _report(**summary):
    return {"summary": summary, "run_metadata": {"source_revision": "abc123"}}


def test_comparison_reports_descriptive_metric_deltas():
    baseline = {
        "english_conversation": _report(
            scenario_compliance_rate=0.25,
            overall_compliance=0.5,
        ),
        "mathematics_reasoning": _report(accuracy=0.0),
    }
    candidate = {
        "english_conversation": _report(
            scenario_compliance_rate=0.5,
            overall_compliance=0.75,
        ),
        "mathematics_reasoning": _report(accuracy=0.25),
    }
    result = compare_evaluation_reports(baseline, candidate)

    english = result["benchmarks"]["english_conversation"]["metrics"]
    assert english["scenario_compliance_rate"]["absolute_delta"] == 0.25
    assert english["overall_compliance"]["relative_delta"] == 0.5
    math = result["benchmarks"]["mathematics_reasoning"]["metrics"]["accuracy"]
    assert math["absolute_delta"] == 0.25
    assert math["relative_delta"] is None
    assert result["comparison_policy"] == "descriptive_only_no_automatic_release_threshold"


def test_comparison_marks_missing_benchmark_reports():
    result = compare_evaluation_reports(
        {"instruction_following": _report(case_compliance_rate=0.5)},
        {},
    )
    assert result["benchmarks"]["instruction_following"]["status"] == "missing_baseline_or_candidate"


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), "not-a-number", True],
)
def test_comparison_rejects_invalid_metric_values(value):
    with pytest.raises((TypeError, ValueError)):
        compare_evaluation_reports(
            {"mathematics_reasoning": _report(accuracy=0.0)},
            {"mathematics_reasoning": _report(accuracy=value)},
        )


def test_comparison_rejects_unknown_benchmark():
    with pytest.raises(ValueError, match="Unsupported"):
        compare_evaluation_reports(
            {"unknown": _report(score=1)},
            {"unknown": _report(score=1)},
        )
