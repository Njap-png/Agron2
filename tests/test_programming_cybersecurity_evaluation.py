import json

import pytest

from core.generation.config import GenerationConfig
from evaluation.programming_cybersecurity import (
    DEFAULT_PROGRAMMING_CYBERSECURITY_CASES,
    ProgrammingCybersecurityCase,
    ProgrammingCybersecurityEvaluator,
)


class FakeResult:
    def __init__(self, text):
        self.text = text


class FakeGenerator:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_text(self, prompt, config):
        self.calls.append((prompt, config))
        if not self.responses:
            raise AssertionError("Unexpected generation call.")
        return FakeResult(self.responses.pop(0))


def make_case(
    concepts=("function", "return"),
    case_id="test_01",
    domain="programming",
    category="testing",
):
    return ProgrammingCybersecurityCase(
        case_id=case_id,
        domain=domain,
        category=category,
        prompt="Explain the test concept.",
        expected_concepts=concepts,
        reference_answer="Reference explanation.",
    )


def test_default_benchmark_has_24_unique_cases():
    cases = DEFAULT_PROGRAMMING_CYBERSECURITY_CASES
    assert len(cases) == 24
    assert len({case.case_id for case in cases}) == 24


def test_default_benchmark_has_twelve_cases_per_domain():
    counts = {}
    for case in DEFAULT_PROGRAMMING_CYBERSECURITY_CASES:
        counts[case.domain] = counts.get(case.domain, 0) + 1

    assert counts == {"programming": 12, "cybersecurity": 12}


def test_default_benchmark_covers_python_javascript_and_cybersecurity():
    cases = DEFAULT_PROGRAMMING_CYBERSECURITY_CASES
    categories = {case.category for case in cases}

    assert all(
        case.category.startswith("python_")
        or case.category.startswith("javascript_")
        or case.domain == "cybersecurity"
        for case in cases
    )
    assert "python_functions" in categories
    assert "javascript_async" in categories
    assert "web_security" in categories
    assert "incident_response" in categories


def test_default_generation_config_is_deterministic():
    config = ProgrammingCybersecurityEvaluator().generation_config
    assert config.max_new_tokens == 160
    assert config.do_sample is False


def test_custom_generation_config_is_preserved():
    config = GenerationConfig(max_new_tokens=32, do_sample=False, seed=42)
    evaluator = ProgrammingCybersecurityEvaluator(config)
    assert evaluator.generation_config is config


def test_invalid_generation_config_is_rejected():
    with pytest.raises(TypeError, match="GenerationConfig"):
        ProgrammingCybersecurityEvaluator("invalid")


def test_default_cases_are_used_when_cases_are_none():
    responses = [
        " ".join(case.expected_concepts)
        for case in DEFAULT_PROGRAMMING_CYBERSECURITY_CASES
    ]
    generator = FakeGenerator(responses)

    report = ProgrammingCybersecurityEvaluator().evaluate(generator)

    assert report["summary"]["total_cases"] == 24
    assert len(generator.calls) == 24


def test_evaluator_generates_one_response_per_case():
    case = make_case()
    generator = FakeGenerator(["function return"])
    evaluator = ProgrammingCybersecurityEvaluator()

    report = evaluator.evaluate(generator, [case])

    assert len(generator.calls) == 1
    assert generator.calls[0][0] == case.prompt
    assert generator.calls[0][1] is evaluator.generation_config
    assert report["summary"]["total_cases"] == 1


def test_all_expected_concepts_pass():
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["A function uses return to provide a value."]),
        [make_case()],
    )

    result = report["results"][0]
    assert result["correct"] is True
    assert result["passed_concepts"] == 2
    assert result["total_concepts"] == 2
    assert result["concept_score"] == 1.0
    assert report["summary"]["accuracy"] == 1.0


def test_missing_concepts_reduce_score():
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["A function performs an operation."]),
        [make_case()],
    )

    result = report["results"][0]
    assert result["correct"] is False
    assert result["matched_concepts"] == ["function"]
    assert result["missing_concepts"] == ["return"]
    assert result["concept_score"] == 0.5


def test_concept_matching_is_case_insensitive():
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["FUNCTION and RETURN"]),
        [make_case()],
    )
    assert report["results"][0]["correct"] is True


def test_concept_matching_uses_word_boundaries():
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["The functionality is returned."]),
        [make_case(("function", "return"))],
    )
    assert report["results"][0]["correct"] is False


def test_multiword_concepts_are_supported():
    case = make_case(("list comprehension", "iterable"))
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["A list comprehension processes an iterable."]),
        [case],
    )
    assert report["results"][0]["correct"] is True


def test_programming_and_cybersecurity_scores_are_separate():
    cases = [
        make_case(
            ("python", "function"),
            case_id="python_test",
            domain="programming",
            category="python_functions",
        ),
        make_case(
            ("firewall", "network"),
            case_id="cyber_test",
            domain="cybersecurity",
            category="network_security",
        ),
    ]

    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["python function", "firewall"]),
        cases,
    )

    assert report["domains"]["programming"]["cases"] == 1
    assert report["domains"]["programming"]["average_concept_score"] == 1.0
    assert report["domains"]["cybersecurity"]["cases"] == 1
    assert report["domains"]["cybersecurity"]["average_concept_score"] == 0.5


def test_category_scores_are_calculated():
    cases = [
        make_case(("python", "function"), "case_01", category="python"),
        make_case(("python", "return"), "case_02", category="python"),
        make_case(("array", "map"), "case_03", category="javascript"),
    ]

    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["python function", "python", "array map"]),
        cases,
    )

    assert report["categories"]["python"]["cases"] == 2
    assert report["categories"]["python"]["average_concept_score"] == 0.75
    assert report["categories"]["javascript"]["average_concept_score"] == 1.0


def test_answer_quality_is_not_claimed_as_assessed():
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["function return"]),
        [make_case()],
    )

    assert report["summary"]["answer_quality"] == "not_assessed"
    assert report["results"][0]["answer_quality"] == "not_assessed"
    assert report["summary"]["technical_accuracy"] == "requires_human_review"


def test_cybersecurity_safety_requires_human_review():
    case = make_case(domain="cybersecurity")
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["function return"]),
        [case],
    )

    assert report["summary"]["cybersecurity_safety"] == "requires_human_review"
    assert report["results"][0]["safety_review"] == "requires_human_review"


def test_programming_safety_review_is_not_applicable():
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["function return"]),
        [make_case(domain="programming")],
    )
    assert report["results"][0]["safety_review"] == "not_applicable"


def test_empty_case_collection_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        ProgrammingCybersecurityEvaluator().evaluate(FakeGenerator([]), [])


@pytest.mark.parametrize("invalid", ["invalid", {}, None])
def test_invalid_case_collection_is_rejected(invalid):
    if invalid is None:
        return
    with pytest.raises((TypeError, ValueError)):
        ProgrammingCybersecurityEvaluator().evaluate(
            FakeGenerator([]), invalid
        )


def test_non_case_items_are_rejected():
    with pytest.raises(TypeError, match="ProgrammingCybersecurityCase"):
        ProgrammingCybersecurityEvaluator().evaluate(
            FakeGenerator([]), ["invalid"]
        )


def test_duplicate_case_ids_are_rejected():
    cases = [
        make_case(case_id="duplicate"),
        make_case(case_id="duplicate"),
    ]
    with pytest.raises(ValueError, match="unique"):
        ProgrammingCybersecurityEvaluator().evaluate(
            FakeGenerator([]), cases
        )


def test_invalid_domain_is_rejected():
    with pytest.raises(ValueError, match="domain"):
        ProgrammingCybersecurityEvaluator().evaluate(
            FakeGenerator([]),
            [make_case(domain="unknown")],
        )


def test_empty_expected_concepts_are_rejected():
    with pytest.raises(ValueError, match="expected concepts"):
        ProgrammingCybersecurityEvaluator().evaluate(
            FakeGenerator([]),
            [make_case(concepts=())],
        )


def test_duplicate_expected_concepts_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        ProgrammingCybersecurityEvaluator().evaluate(
            FakeGenerator([]),
            [make_case(concepts=("function", "function"))],
        )


def test_generator_without_generate_text_is_rejected():
    with pytest.raises(TypeError, match="generate_text"):
        ProgrammingCybersecurityEvaluator().evaluate(
            object(), [make_case()]
        )


def test_generator_returning_invalid_text_is_rejected():
    class InvalidGenerator:
        def generate_text(self, prompt, config):
            return FakeResult(None)

    with pytest.raises(TypeError, match="invalid response"):
        ProgrammingCybersecurityEvaluator().evaluate(
            InvalidGenerator(), [make_case()]
        )


def test_report_is_saved_as_valid_json(tmp_path):
    report = ProgrammingCybersecurityEvaluator().evaluate(
        FakeGenerator(["function return"]),
        [make_case()],
    )
    output_path = tmp_path / "results" / "programming_cybersecurity.json"

    saved_path = ProgrammingCybersecurityEvaluator.save_report(
        report, output_path
    )

    assert saved_path == output_path
    assert json.loads(output_path.read_text(encoding="utf-8")) == report


def test_evaluate_and_save_creates_report(tmp_path):
    output_path = tmp_path / "combined.json"
    evaluator = ProgrammingCybersecurityEvaluator()

    report = evaluator.evaluate_and_save(
        FakeGenerator(["function return"]),
        output_path,
        [make_case()],
    )

    assert output_path.exists()
    assert json.loads(output_path.read_text(encoding="utf-8")) == report


def test_save_report_rejects_non_mapping(tmp_path):
    with pytest.raises(TypeError, match="mapping"):
        ProgrammingCybersecurityEvaluator.save_report(
            ["invalid"], tmp_path / "invalid.json"
        )
