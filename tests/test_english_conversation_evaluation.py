import json
from pathlib import Path

import pytest

from core.generation.config import GenerationConfig
from evaluation.english_conversation import (
    ConversationScenario,
    ConversationTurn,
    DEFAULT_CONVERSATION_SCENARIOS,
    EnglishConversationEvaluator,
)


class FakeGenerator:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.configs = []

    def generate_text(self, prompt, config=None):
        self.prompts.append(prompt)
        self.configs.append(config)
        if not self.responses:
            raise AssertionError("Unexpected generation call.")
        return type("Result", (), {"text": self.responses.pop(0)})()


def make_scenario(checks=None, messages=None, case_id="custom_01"):
    checks = {"required_terms": ["hello"]} if checks is None else checks
    messages = ["Hello there.", "How are you?"] if messages is None else messages
    turns = tuple(ConversationTurn(message, checks) for message in messages)
    return ConversationScenario(case_id, "custom", turns)


def test_default_benchmark_has_twelve_scenarios():
    assert len(DEFAULT_CONVERSATION_SCENARIOS) == 12


def test_default_benchmark_has_six_categories():
    assert len({s.category for s in DEFAULT_CONVERSATION_SCENARIOS}) == 6


def test_default_scenario_ids_are_unique():
    ids = [s.case_id for s in DEFAULT_CONVERSATION_SCENARIOS]
    assert len(ids) == len(set(ids))


def test_default_scenarios_have_two_turns_each():
    assert all(len(s.turns) == 2 for s in DEFAULT_CONVERSATION_SCENARIOS)


def test_default_generation_config_is_none():
    assert EnglishConversationEvaluator().generation_config is None


def test_custom_generation_config_is_preserved():
    config = GenerationConfig(max_new_tokens=12, do_sample=False)
    assert EnglishConversationEvaluator(config).generation_config is config


def test_invalid_generation_config_is_rejected():
    with pytest.raises(TypeError):
        EnglishConversationEvaluator("invalid")


def test_none_scenarios_selects_default_benchmark():
    generator = FakeGenerator(["Hello there."] * 24)
    report = EnglishConversationEvaluator().evaluate(generator, None)
    assert report["summary"]["total_scenarios"] == 12
    assert report["summary"]["total_turns"] == 24


def test_empty_scenario_collections_are_rejected():
    for invalid in ([], ()):
        with pytest.raises(ValueError):
            EnglishConversationEvaluator().evaluate(FakeGenerator([]), invalid)


@pytest.mark.parametrize("invalid", ["invalid", {}])
def test_wrong_scenario_collection_types_are_rejected(invalid):
    with pytest.raises(ValueError):
        EnglishConversationEvaluator().evaluate(FakeGenerator([]), invalid)


def test_evaluate_calls_generator_for_every_turn():
    scenario = make_scenario()
    generator = FakeGenerator(["Hello there.", "Hello again."])
    EnglishConversationEvaluator().evaluate(generator, [scenario])
    assert len(generator.prompts) == 2


def test_generation_config_is_passed_to_every_turn():
    config = GenerationConfig(max_new_tokens=12, do_sample=False)
    generator = FakeGenerator(["Hello there.", "Hello again."])
    EnglishConversationEvaluator(config).evaluate(generator, [make_scenario()])
    assert generator.configs == [config, config]


def test_conversation_history_is_carried_forward():
    generator = FakeGenerator(["Hello there.", "Hello again."])
    EnglishConversationEvaluator().evaluate(generator, [make_scenario()])
    assert "User: Hello there?" not in generator.prompts[1]
    assert "User: Hello there." in generator.prompts[1]
    assert "Assistant: Hello there." in generator.prompts[1]


def test_required_terms_are_case_insensitive():
    result = EnglishConversationEvaluator._check_response(
        "HELLO friend", {"required_terms": ["hello"]}
    )
    assert result["compliant"] is True


def test_required_terms_use_word_boundaries():
    result = EnglishConversationEvaluator._check_response(
        "shelloworld", {"required_terms": ["hello"]}
    )
    assert result["compliant"] is False


def test_required_phrases_are_case_insensitive():
    result = EnglishConversationEvaluator._check_response(
        "Nice To Meet You", {"required_phrases": ["nice to meet you"]}
    )
    assert result["compliant"] is True


def test_minimum_word_count_passes():
    result = EnglishConversationEvaluator._check_response(
        "one two three", {"min_words": 3}
    )
    assert result["compliant"] is True


def test_maximum_word_count_passes():
    result = EnglishConversationEvaluator._check_response(
        "one two", {"max_words": 2}
    )
    assert result["compliant"] is True


def test_minimum_word_count_rejects_short_response():
    result = EnglishConversationEvaluator._check_response(
        "one two", {"min_words": 3}
    )
    assert result["compliant"] is False


def test_maximum_word_count_rejects_long_response():
    result = EnglishConversationEvaluator._check_response(
        "one two three", {"max_words": 2}
    )
    assert result["compliant"] is False


def test_question_ending_check_passes():
    result = EnglishConversationEvaluator._check_response(
        "How are you?", {"ends_with_question": True}
    )
    assert result["compliant"] is True


def test_question_ending_check_fails():
    result = EnglishConversationEvaluator._check_response(
        "I am fine.", {"ends_with_question": True}
    )
    assert result["compliant"] is False


def test_question_ending_false_passes_for_statement():
    result = EnglishConversationEvaluator._check_response(
        "I am fine.", {"ends_with_question": False}
    )
    assert result["compliant"] is True


def test_multiple_checks_are_scored_independently():
    result = EnglishConversationEvaluator._check_response(
        "Hello there.", {"required_terms": ["hello"], "min_words": 5}
    )
    assert result["passed_checks"] == 1
    assert result["total_checks"] == 2
    assert result["compliance_score"] == 0.5


def test_partial_compliance_is_reported():
    generator = FakeGenerator(["Hello there.", "Goodbye."])
    report = EnglishConversationEvaluator().evaluate(
        generator, [make_scenario()]
    )
    scenario = report["results"][0]
    assert scenario["passed_checks"] == 1
    assert scenario["total_checks"] == 2
    assert scenario["compliance_score"] == 0.5


def test_summary_counts_scenarios_turns_and_checks():
    generator = FakeGenerator(["Hello there."] * 4)
    report = EnglishConversationEvaluator().evaluate(
        generator, [make_scenario(), make_scenario(case_id="custom_02")]
    )
    assert report["summary"]["total_scenarios"] == 2
    assert report["summary"]["total_turns"] == 4
    assert report["summary"]["total_checks"] == 4


def test_category_scores_are_recorded():
    generator = FakeGenerator(["Hello there."] * 2)
    report = EnglishConversationEvaluator().evaluate(
        generator, [make_scenario()]
    )
    assert "custom" in report["categories"]
    assert report["categories"]["custom"]["scenarios"] == 1


def test_conversation_quality_is_not_assessed():
    generator = FakeGenerator(["Hello there."] * 2)
    report = EnglishConversationEvaluator().evaluate(
        generator, [make_scenario()]
    )
    assert report["summary"]["conversation_quality"] == "not_assessed"
    assert report["results"][0]["conversation_quality"] == "not_assessed"


def test_individual_turns_are_recorded():
    generator = FakeGenerator(["Hello there.", "Hello again."])
    report = EnglishConversationEvaluator().evaluate(
        generator, [make_scenario()]
    )
    assert len(report["results"][0]["turns"]) == 2


def test_report_has_benchmark_metadata():
    generator = FakeGenerator(["Hello there."] * 2)
    report = EnglishConversationEvaluator().evaluate(
        generator, [make_scenario()]
    )
    assert report["schema_version"] == 1
    assert report["benchmark"] == "agron2_english_conversation"
    assert report["generator"] == "FakeGenerator"
    assert report["evaluated_at"]


def test_generator_without_generate_text_is_rejected():
    with pytest.raises(TypeError):
        EnglishConversationEvaluator().evaluate(object(), [make_scenario()])


def test_non_string_generated_response_is_rejected():
    class InvalidGenerator:
        def generate_text(self, prompt, config=None):
            return type("Result", (), {"text": 123})()

    with pytest.raises((TypeError, ValueError)):
        EnglishConversationEvaluator().evaluate(
            InvalidGenerator(), [make_scenario()]
        )


def test_wrong_scenario_type_is_rejected():
    with pytest.raises(TypeError):
        EnglishConversationEvaluator().evaluate(FakeGenerator([]), ["invalid"])


def test_duplicate_scenario_ids_are_rejected():
    scenarios = [make_scenario(), make_scenario()]
    with pytest.raises(ValueError):
        EnglishConversationEvaluator().evaluate(FakeGenerator([]), scenarios)


def test_empty_scenario_id_is_rejected():
    scenario = make_scenario(case_id=" ")
    with pytest.raises(ValueError):
        EnglishConversationEvaluator().evaluate(FakeGenerator([]), [scenario])


def test_empty_turns_are_rejected():
    scenario = ConversationScenario("empty", "custom", ())
    with pytest.raises(ValueError):
        EnglishConversationEvaluator().evaluate(FakeGenerator([]), [scenario])


def test_empty_user_message_is_rejected():
    scenario = make_scenario(messages=[" "])
    with pytest.raises(ValueError):
        EnglishConversationEvaluator().evaluate(FakeGenerator([]), [scenario])


def test_invalid_check_name_is_rejected():
    scenario = make_scenario(checks={"unknown_check": True})
    with pytest.raises(ValueError):
        EnglishConversationEvaluator().evaluate(FakeGenerator([]), [scenario])


@pytest.mark.parametrize(
    "checks",
    [
        {"min_words": -1},
        {"max_words": True},
        {"required_terms": []},
        {"required_terms": [""]},
        {"required_phrases": []},
        {"ends_with_question": "yes"},
    ],
)
def test_invalid_check_values_are_rejected(checks):
    scenario = make_scenario(checks=checks)
    with pytest.raises(ValueError):
        EnglishConversationEvaluator().evaluate(FakeGenerator([]), [scenario])


def test_report_can_be_saved_as_json(tmp_path):
    generator = FakeGenerator(["Hello there."] * 2)
    report = EnglishConversationEvaluator().evaluate(
        generator, [make_scenario()]
    )
    output = tmp_path / "nested" / "report.json"
    saved = EnglishConversationEvaluator.save_report(report, output)
    assert saved == output
    assert json.loads(output.read_text(encoding="utf-8"))["benchmark"] == (
        "agron2_english_conversation"
    )


def test_save_report_rejects_non_mapping(tmp_path):
    with pytest.raises(TypeError):
        EnglishConversationEvaluator.save_report([], tmp_path / "report.json")


def test_evaluate_and_save_returns_and_saves_report(tmp_path):
    generator = FakeGenerator(["Hello there."] * 2)
    output = tmp_path / "report.json"
    report = EnglishConversationEvaluator().evaluate_and_save(
        generator, output, [make_scenario()]
    )
    assert output.is_file()
    assert json.loads(output.read_text(encoding="utf-8")) == report


def test_default_benchmark_total_turn_count():
    assert sum(len(s.turns) for s in DEFAULT_CONVERSATION_SCENARIOS) == 24


def test_none_scenario_uses_all_default_ids():
    generator = FakeGenerator(["Hello there."] * 24)
    report = EnglishConversationEvaluator().evaluate(generator)
    assert {r["case_id"] for r in report["results"]} == {
        s.case_id for s in DEFAULT_CONVERSATION_SCENARIOS
    }
