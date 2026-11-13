import json

import pytest

from core.generation.config import GenerationConfig
from evaluation.mathematics_reasoning import (
    DEFAULT_MATHEMATICS_CASES,
    MathematicsReasoningCase,
    MathematicsReasoningEvaluator,
)


class FakeResult:
    def __init__(self, text):
        self.text = text


class FakeGenerator:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.configs = []

    def generate_text(self, prompt, config):
        self.prompts.append(prompt)
        self.configs.append(config)
        if not self.responses:
            raise AssertionError("Unexpected generation call.")
        return FakeResult(self.responses.pop(0))


def make_case(expected_answer="42", prompt="Calculate the answer.",
              case_id="test_01", category="testing"):
    return MathematicsReasoningCase(
        case_id=case_id,
        category=category,
        prompt=prompt,
        expected_answer=expected_answer,
        reference_solution="Reference calculation.",
    )


def test_default_benchmark_has_twelve_unique_cases():
    cases = DEFAULT_MATHEMATICS_CASES
    assert len(cases) == 12
    assert len({case.case_id for case in cases}) == 12
    assert len({case.category for case in cases}) == 6


def test_default_benchmark_covers_expected_categories():
    assert {case.category for case in DEFAULT_MATHEMATICS_CASES} == {
        "arithmetic", "algebra", "equations", "geometry",
        "mathematical_reasoning", "mathematical_word_problems",
    }


def test_default_generation_config_is_deterministic():
    config = MathematicsReasoningEvaluator().generation_config
    assert config.max_new_tokens == 128
    assert config.do_sample is False


def test_custom_generation_config_is_preserved():
    config = GenerationConfig(max_new_tokens=32, do_sample=False, seed=42)
    assert MathematicsReasoningEvaluator(config).generation_config is config


def test_invalid_generation_config_is_rejected():
    with pytest.raises(TypeError, match="GenerationConfig"):
        MathematicsReasoningEvaluator("invalid")


def test_default_cases_are_used_when_cases_are_none():
    generator = FakeGenerator(["42"] * 12)
    report = MathematicsReasoningEvaluator().evaluate(generator)
    assert report["summary"]["total_cases"] == 12
    assert len(generator.prompts) == 12


def test_evaluator_generates_one_response_per_case():
    case = make_case(prompt="What is six times seven?")
    generator = FakeGenerator(["42"])
    evaluator = MathematicsReasoningEvaluator()
    report = evaluator.evaluate(generator, [case])
    assert generator.prompts == [case.prompt]
    assert generator.configs == [evaluator.generation_config]
    assert report["summary"]["total_cases"] == 1


def test_correct_final_numerical_answer_passes():
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["The calculation gives 42."]), [make_case()])
    result = report["results"][0]
    assert result["correct"] is True
    assert result["extracted_answer"] == "42"
    assert report["summary"]["accuracy"] == 1.0


def test_incorrect_final_numerical_answer_fails():
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["The answer is 41."]), [make_case()])
    result = report["results"][0]
    assert result["correct"] is False
    assert result["extracted_answer"] == "41"
    assert report["summary"]["incorrect_cases"] == 1


def test_labeled_final_answer_is_extracted():
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["First I calculate 6 times 7.\nFinal answer: 42"]),
        [make_case()])
    assert report["results"][0]["final_answer"] == "42"
    assert report["results"][0]["correct"] is True


def test_last_number_is_used_not_an_earlier_correct_number():
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["The possible values are 42 and 43."]), [make_case()])
    result = report["results"][0]
    assert result["extracted_answer"] == "43"
    assert result["correct"] is False


def test_answer_without_a_number_fails():
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["I cannot calculate this."]), [make_case()])
    result = report["results"][0]
    assert result["extracted_answer"] is None
    assert result["correct"] is False


def test_decimal_answers_are_compared_exactly():
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["Final answer: 3.5"]),
        [make_case(expected_answer="3.5")])
    assert report["results"][0]["correct"] is True


def test_comma_formatted_numbers_are_supported():
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["Final answer: 1,200"]),
        [make_case(expected_answer="1200")])
    assert report["results"][0]["correct"] is True


def test_reasoning_quality_is_not_claimed_as_automatically_assessed():
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["42"]), [make_case()])
    assert report["summary"]["reasoning_quality"] == "not_assessed"
    assert report["results"][0]["reasoning_quality"] == "not_assessed"


def test_category_accuracy_is_calculated():
    cases = [
        make_case("42", case_id="case_01", category="arithmetic"),
        make_case("10", case_id="case_02", category="arithmetic"),
        make_case("7", case_id="case_03", category="algebra"),
    ]
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["42", "9", "7"]), cases)
    assert report["categories"]["arithmetic"]["cases"] == 2
    assert report["categories"]["arithmetic"]["correct_cases"] == 1
    assert report["categories"]["arithmetic"]["accuracy"] == 0.5
    assert report["categories"]["algebra"]["accuracy"] == 1.0


def test_empty_case_collection_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        MathematicsReasoningEvaluator().evaluate(FakeGenerator([]), [])


@pytest.mark.parametrize("invalid", ["invalid", {}])
def test_invalid_case_collection_is_rejected(invalid):
    with pytest.raises((TypeError, ValueError)):
        MathematicsReasoningEvaluator().evaluate(FakeGenerator([]), invalid)


def test_non_case_items_are_rejected():
    with pytest.raises(TypeError, match="MathematicsReasoningCase"):
        MathematicsReasoningEvaluator().evaluate(FakeGenerator([]), ["invalid"])


def test_duplicate_case_ids_are_rejected():
    cases = [make_case(case_id="duplicate"), make_case(case_id="duplicate")]
    with pytest.raises(ValueError, match="unique"):
        MathematicsReasoningEvaluator().evaluate(FakeGenerator([]), cases)


@pytest.mark.parametrize("expected", ["", "not-a-number", "NaN", "Infinity"])
def test_invalid_expected_answers_are_rejected(expected):
    with pytest.raises(ValueError):
        MathematicsReasoningEvaluator().evaluate(
            FakeGenerator([]), [make_case(expected_answer=expected)])


def test_generator_without_generate_text_is_rejected():
    with pytest.raises(TypeError, match="generate_text"):
        MathematicsReasoningEvaluator().evaluate(object(), [make_case()])


def test_generator_returning_invalid_text_is_rejected():
    class InvalidGenerator:
        def generate_text(self, prompt, config):
            return FakeResult(None)

    with pytest.raises(TypeError, match="invalid response"):
        MathematicsReasoningEvaluator().evaluate(
            InvalidGenerator(), [make_case()])


def test_report_is_saved_as_valid_json(tmp_path):
    report = MathematicsReasoningEvaluator().evaluate(
        FakeGenerator(["42"]), [make_case()])
    output_path = tmp_path / "results" / "mathematics.json"
    saved_path = MathematicsReasoningEvaluator.save_report(report, output_path)
    assert saved_path == output_path
    assert json.loads(output_path.read_text(encoding="utf-8")) == report


def test_save_report_rejects_non_mapping():
    with pytest.raises(TypeError, match="mapping"):
        MathematicsReasoningEvaluator.save_report([], "unused.json")


def test_evaluate_and_save_returns_report_and_writes_file(tmp_path):
    output_path = tmp_path / "mathematics.json"
    report = MathematicsReasoningEvaluator().evaluate_and_save(
        FakeGenerator(["42"]), output_path, cases=[make_case()])
    assert output_path.is_file()
    assert json.loads(output_path.read_text(encoding="utf-8")) == report
