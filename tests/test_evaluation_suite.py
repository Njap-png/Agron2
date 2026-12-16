from evaluation.evaluator import EvaluationSuite


class DummyGenerator:
    def generate_text(self, prompt, generation_config=None):
        return "controlled test response"


def test_evaluation_suite_runs_and_saves_selected_benchmarks(tmp_path):
    calls = []

    class FakeEvaluator:
        def evaluate(self, generator):
            calls.append(("evaluate", generator))
            return {"score": 1.0}

        def save_report(self, report, output_path):
            calls.append(("save", report, output_path))

    generator = DummyGenerator()

    suite = EvaluationSuite(
        output_dir=tmp_path,
        evaluators={"example": FakeEvaluator},
    )

    reports = suite.evaluate(generator)

    assert reports["example"]["score"] == 1.0
    assert reports["example"]["run_metadata"]["schema_version"] == 1
    assert "environment" in reports["example"]["run_metadata"]
    assert calls[0] == ("evaluate", generator)
    assert calls[1][0] == "save"
    assert calls[1][1]["score"] == 1.0
    assert calls[1][1]["run_metadata"]["schema_version"] == 1
    assert "environment" in calls[1][1]["run_metadata"]
    assert calls[1][2] == tmp_path / "agron2_example.json"


def test_evaluation_suite_rejects_unknown_benchmark():
    import pytest

    suite = EvaluationSuite(evaluators={"example": object})

    with pytest.raises(ValueError, match="Unknown evaluation"):
        suite.evaluate(DummyGenerator(), selected=["missing"])


def test_evaluation_suite_rejects_generator_without_generate_text():
    import pytest

    suite = EvaluationSuite(evaluators={"example": object})

    with pytest.raises(TypeError, match="generate_text"):
        suite.evaluate(object())
