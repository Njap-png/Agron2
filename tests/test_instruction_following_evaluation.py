import json

import pytest

from core.generation.config import GenerationConfig
from evaluation.instruction_following import (
    DEFAULT_INSTRUCTION_CASES,
    InstructionCase,
    InstructionFollowingEvaluator,
)


class FakeResult:
    def __init__(self, text):
        self.text = text


class FakeGenerator:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def generate_text(self, prompt, config):
        self.calls.append((prompt, config))
        return FakeResult(self.responses[prompt])


def make_case(checks=None):
    return InstructionCase(
        case_id="test_01",
        category="testing",
        prompt="Test prompt",
        checks=checks or {"required_terms": ["hello"]},
        reference_answer="hello",
    )


def make_generator(response="hello world"):
    return FakeGenerator({"Test prompt": response})


def test_default_benchmark_contains_twelve_unique_cases():
    cases = DEFAULT_INSTRUCTION_CASES

    assert len(cases) == 12
    assert len({case.case_id for case in cases}) == 12
    assert len({case.category for case in cases}) == 6


def test_default_generation_config_is_deterministic():
    evaluator = InstructionFollowingEvaluator()

    assert evaluator.generation_config.max_new_tokens == 96
    assert evaluator.generation_config.do_sample is False


def test_custom_generation_config_is_preserved():
    config = GenerationConfig(max_new_tokens=20, seed=42)
    evaluator = InstructionFollowingEvaluator(config)

    assert evaluator.generation_config is config


def test_invalid_generation_config_is_rejected():
    with pytest.raises(TypeError, match="GenerationConfig"):
        InstructionFollowingEvaluator("invalid")


def test_evaluator_generates_one_response_per_case():
    evaluator = InstructionFollowingEvaluator()
    generator = make_generator()

    report = evaluator.evaluate(generator, [make_case()])

    assert len(generator.calls) == 1
    assert generator.calls[0][0] == "Test prompt"
    assert generator.calls[0][1] is evaluator.generation_config
    assert report["summary"]["total_cases"] == 1


def test_evaluator_scores_required_terms():
    case = make_case({"required_terms": ["hello", "world"]})
    report = InstructionFollowingEvaluator().evaluate(
        make_generator("Hello, world!"),
        [case],
    )

    result = report["results"][0]
    assert result["compliant"] is True
    assert result["passed_checks"] == 1
    assert result["compliance_score"] == 1.0


def test_required_terms_use_word_boundaries():
    case = make_case({"required_terms": ["cat"]})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("concatenate"),
        [case],
    )

    assert report["results"][0]["compliant"] is False


def test_required_phrases_are_case_insensitive():
    case = make_case({"required_phrases": ["learning takes practice"]})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("LEARNING TAKES PRACTICE."),
        [case],
    )

    assert report["results"][0]["compliant"] is True


def test_minimum_word_count():
    case = make_case({"min_words": 4})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("one two three four"),
        [case],
    )

    assert report["results"][0]["compliant"] is True


def test_maximum_word_count():
    case = make_case({"max_words": 3})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("one two three four"),
        [case],
    )

    assert report["results"][0]["compliant"] is False


def test_exact_bullet_count():
    case = make_case({"bullet_count": 2})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("- first\n- second"),
        [case],
    )

    assert report["results"][0]["compliant"] is True


def test_bullet_count_rejects_extra_bullets():
    case = make_case({"bullet_count": 2})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("- first\n- second\n- third"),
        [case],
    )

    assert report["results"][0]["compliant"] is False


def test_exact_numbered_step_count():
    case = make_case({"numbered_steps": 3})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("1. First\n2. Second\n3. Third"),
        [case],
    )

    assert report["results"][0]["compliant"] is True


def test_numbered_steps_reject_extra_steps():
    case = make_case({"numbered_steps": 2})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("1. First\n2. Second\n3. Third"),
        [case],
    )

    assert report["results"][0]["compliant"] is False


def test_code_fence_check():
    case = make_case({"contains_code": True})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("```python\nprint('hello')\n```"),
        [case],
    )

    assert report["results"][0]["compliant"] is True


def test_missing_code_fence_fails_code_check():
    case = make_case({"contains_code": True})

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("print('hello')"),
        [case],
    )

    assert report["results"][0]["compliant"] is False


def test_multiple_checks_are_scored_independently():
    case = make_case({
        "required_terms": ["hello"],
        "min_words": 2,
        "max_words": 3,
    })

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("hello world"),
        [case],
    )

    result = report["results"][0]
    assert result["total_checks"] == 3
    assert result["passed_checks"] == 3
    assert result["compliance_score"] == 1.0


def test_partial_compliance_is_calculated_correctly():
    case = make_case({
        "required_terms": ["hello", "missing"],
        "max_words": 3,
    })

    report = InstructionFollowingEvaluator().evaluate(
        make_generator("hello world"),
        [case],
    )

    result = report["results"][0]
    assert result["passed_checks"] == 1
    assert result["total_checks"] == 2
    assert result["compliance_score"] == 0.5


def test_summary_and_category_scores_are_calculated():
    cases = [
        InstructionCase(
            "a", "formatting", "Prompt A",
            {"bullet_count": 2},
        ),
        InstructionCase(
            "b", "formatting", "Prompt B",
            {"bullet_count": 1},
        ),
    ]
    generator = FakeGenerator({
        "Prompt A": "- one\n- two",
        "Prompt B": "- one\n- two",
    })

    report = InstructionFollowingEvaluator().evaluate(generator, cases)

    assert report["summary"]["total_cases"] == 2
    assert report["summary"]["compliant_cases"] == 1
    assert report["summary"]["case_compliance_rate"] == 0.5
    assert report["summary"]["total_checks"] == 2
    assert report["summary"]["passed_checks"] == 1
    assert report["summary"]["overall_compliance"] == 0.5
    assert report["categories"]["formatting"]["cases"] == 2
    assert report["categories"]["formatting"]["mean_compliance"] == 0.5


def test_answer_quality_is_never_claimed_as_assessed():
    report = InstructionFollowingEvaluator().evaluate(
        make_generator(),
        [make_case()],
    )

    assert report["summary"]["answer_quality"] == "not_assessed"
    assert report["results"][0]["answer_quality"] == "not_assessed"


def test_generator_without_generate_text_is_rejected():
    with pytest.raises(TypeError, match="generate_text"):
        InstructionFollowingEvaluator().evaluate(object(), [make_case()])


def test_invalid_generated_response_is_rejected():
    class InvalidGenerator:
        def generate_text(self, prompt, config):
            return object()

    with pytest.raises(TypeError, match="invalid response"):
        InstructionFollowingEvaluator().evaluate(
            InvalidGenerator(),
            [make_case()],
        )


@pytest.mark.parametrize("cases", [None, "invalid", b"invalid", {}])
def test_invalid_case_collections_are_rejected(cases):
    if cases is None:
        return

    with pytest.raises(TypeError):
        InstructionFollowingEvaluator._validate_cases(cases)


def test_empty_case_collection_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        InstructionFollowingEvaluator().evaluate(make_generator(), [])


def test_non_case_items_are_rejected():
    with pytest.raises(TypeError, match="InstructionCase"):
        InstructionFollowingEvaluator().evaluate(make_generator(), [object()])


def test_duplicate_case_ids_are_rejected():
    case = make_case()

    with pytest.raises(ValueError, match="unique"):
        InstructionFollowingEvaluator().evaluate(
            make_generator(),
            [case, case],
        )


def test_empty_prompt_is_rejected():
    case = InstructionCase("x", "test", " ", {"min_words": 1})

    with pytest.raises(ValueError, match="empty prompt"):
        InstructionFollowingEvaluator().evaluate(make_generator(), [case])


def test_unknown_check_is_rejected():
    case = make_case({"unknown_check": True})

    with pytest.raises(ValueError, match="unsupported checks"):
        InstructionFollowingEvaluator().evaluate(make_generator(), [case])


@pytest.mark.parametrize(
    "checks",
    [
        {"min_words": -1},
        {"max_words": True},
        {"required_terms": []},
        {"required_terms": [""]},
        {"required_phrases": "hello"},
        {"bullet_count": -1},
        {"numbered_steps": True},
        {"contains_code": "yes"},
    ],
)
def test_invalid_check_values_are_rejected(checks):
    case = make_case(checks)

    with pytest.raises((TypeError, ValueError)):
        InstructionFollowingEvaluator().evaluate(make_generator(), [case])


def test_report_is_saved_as_valid_json(tmp_path):
    report = InstructionFollowingEvaluator().evaluate(
        make_generator(),
        [make_case()],
    )
    output = tmp_path / "reports" / "instruction_report.json"

    returned_path = InstructionFollowingEvaluator.save_report(report, output)

    assert returned_path == output
    assert output.is_file()

    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["benchmark"] == "Agron 2.0 Basic Instruction Following"
    assert loaded["summary"]["total_cases"] == 1


def test_save_report_rejects_non_mapping():
    with pytest.raises(TypeError, match="mapping"):
        InstructionFollowingEvaluator.save_report([], "report.json")


def test_evaluate_and_save_runs_and_writes_report(tmp_path):
    output = tmp_path / "report.json"
    generator = make_generator()

    report = InstructionFollowingEvaluator().evaluate_and_save(
        generator,
        output,
        [make_case()],
    )

    assert output.is_file()
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert len(generator.calls) == 1
