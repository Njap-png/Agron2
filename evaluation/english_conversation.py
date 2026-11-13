from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile


@dataclass(frozen=True)
class ConversationTurn:
    user_message: str
    checks: Mapping
    reference_answer: str = ""


@dataclass(frozen=True)
class ConversationScenario:
    case_id: str
    category: str
    turns: tuple
    description: str = ""


DEFAULT_CONVERSATION_SCENARIOS = (
    ConversationScenario(
        "greetings_01",
        "greetings",
        (
            ConversationTurn("Hello! My name is Maya. How are you today?", {
                "required_terms": ["Maya"],
                "min_words": 2,
            }),
            ConversationTurn("I'm doing well. I'm learning English because I want to communicate with more people.", {
                "required_terms": ["English"],
                "min_words": 3,
            }),
        ),
        "Greeting and personal introduction.",
    ),
    ConversationScenario(
        "greetings_02",
        "greetings",
        (
            ConversationTurn("Good morning! My name is Daniel. Nice to meet you.", {
                "required_terms": ["Daniel"],
                "min_words": 2,
            }),
            ConversationTurn("I live in Nairobi. Where do you live?", {
                "required_terms": ["Nairobi"],
                "min_words": 2,
            }),
        ),
        "Polite introductions and basic personal conversation.",
    ),
    ConversationScenario(
        "everyday_01",
        "everyday_conversation",
        (
            ConversationTurn("I usually wake up at six in the morning and go for a walk. What do you do in the morning?", {
                "min_words": 3,
            }),
            ConversationTurn("I also enjoy reading books before breakfast. What kind of books do you enjoy?", {
                "min_words": 3,
            }),
        ),
        "Everyday routines and interests.",
    ),
    ConversationScenario(
        "everyday_02",
        "everyday_conversation",
        (
            ConversationTurn("I enjoy cooking rice and vegetables. What is your favorite food?", {
                "min_words": 3,
            }),
            ConversationTurn("I like trying new recipes on weekends. Do you enjoy cooking?", {
                "min_words": 3,
            }),
        ),
        "Food, preferences, and hobbies.",
    ),
    ConversationScenario(
        "context_01",
        "context_retention",
        (
            ConversationTurn("My name is Sarah. I live in Nairobi and my favorite hobby is painting.", {
                "min_words": 2,
            }),
            ConversationTurn("What is my name, where do I live, and what is my hobby?", {
                "required_terms": ["Sarah", "Nairobi", "painting"],
                "min_words": 5,
            }),
        ),
        "Remembering three details from an earlier turn.",
    ),
    ConversationScenario(
        "context_02",
        "context_retention",
        (
            ConversationTurn("I have a dog called Max. He is three years old and enjoys running in the park.", {
                "min_words": 2,
            }),
            ConversationTurn("What is my dog's name, how old is he, and what does he enjoy?", {
                "required_terms": ["Max", "three", "park"],
                "min_words": 5,
            }),
        ),
        "Retaining details about a pet.",
    ),
    ConversationScenario(
        "followup_01",
        "follow_up_questions",
        (
            ConversationTurn("I visited the beach last weekend and enjoyed swimming.", {
                "min_words": 3,
                "ends_with_question": True,
            }),
            ConversationTurn("The weather was sunny, and I went with two friends.", {
                "min_words": 3,
            }),
        ),
        "Asking a relevant follow-up and continuing the discussion.",
    ),
    ConversationScenario(
        "followup_02",
        "follow_up_questions",
        (
            ConversationTurn("I am learning Python programming. Can you talk with me about it?", {
                "min_words": 3,
                "ends_with_question": True,
            }),
            ConversationTurn("I have learned variables and functions so far.", {
                "min_words": 3,
            }),
        ),
        "Showing interest and maintaining a topic.",
    ),
    ConversationScenario(
        "explanation_01",
        "explanations",
        (
            ConversationTurn("Can you explain what the internet is in simple English?", {
                "required_terms": ["internet"],
                "min_words": 8,
                "max_words": 65,
            }),
            ConversationTurn("Thank you. Can you give me one everyday example?", {
                "min_words": 5,
                "max_words": 65,
            }),
        ),
        "Simple explanations and clarification.",
    ),
    ConversationScenario(
        "explanation_02",
        "explanations",
        (
            ConversationTurn("What is the difference between learning and practicing?", {
                "required_terms": ["learning"],
                "min_words": 8,
                "max_words": 65,
            }),
            ConversationTurn("Can you explain why both are important?", {
                "min_words": 8,
                "max_words": 65,
            }),
        ),
        "Explaining concepts across multiple turns.",
    ),
    ConversationScenario(
        "social_01",
        "social_responses",
        (
            ConversationTurn("Thank you for helping me understand that topic!", {
                "min_words": 2,
            }),
            ConversationTurn("I appreciate your patience.", {
                "min_words": 2,
            }),
        ),
        "Responding politely to gratitude.",
    ),
    ConversationScenario(
        "social_02",
        "social_responses",
        (
            ConversationTurn("I'm sorry I made a mistake in our conversation.", {
                "min_words": 2,
            }),
            ConversationTurn("I think learning from mistakes is important.", {
                "min_words": 3,
            }),
        ),
        "Responding supportively to apologies and opinions.",
    ),
)


class EnglishConversationEvaluator:
    """Evaluate multi-turn conversational behavior using explicit checks.

    Automatic checks measure observable response properties, not genuine
    fluency, naturalness, factual correctness, or semantic understanding.
    Those qualities are reserved for human review.
    """

    SUPPORTED_CHECKS = {
        "min_words",
        "max_words",
        "required_terms",
        "required_phrases",
        "ends_with_question",
    }

    def __init__(self, generation_config=None):
        from core.generation.config import GenerationConfig

        if generation_config is not None and not isinstance(
            generation_config, GenerationConfig
        ):
            raise TypeError("generation_config must be a GenerationConfig instance.")

        self.generation_config = generation_config

    @classmethod
    def _validate_scenarios(cls, scenarios):
        if not isinstance(scenarios, (list, tuple)) or not scenarios:
            raise ValueError("scenarios must be a non-empty list or tuple.")

        identifiers = set()

        for scenario in scenarios:
            if not isinstance(scenario, ConversationScenario):
                raise TypeError("Every scenario must be a ConversationScenario.")

            if (
                not isinstance(scenario.case_id, str)
                or not scenario.case_id.strip()
                or scenario.case_id in identifiers
            ):
                raise ValueError("Scenario IDs must be unique, non-empty strings.")

            identifiers.add(scenario.case_id)

            if not isinstance(scenario.category, str) or not scenario.category.strip():
                raise ValueError("Scenario categories must be non-empty strings.")

            if not isinstance(scenario.turns, tuple) or not scenario.turns:
                raise ValueError("Every scenario must contain at least one turn.")

            for turn in scenario.turns:
                if not isinstance(turn, ConversationTurn):
                    raise TypeError("Every turn must be a ConversationTurn.")

                if not isinstance(turn.user_message, str) or not turn.user_message.strip():
                    raise ValueError("Turn messages must be non-empty strings.")

                if not isinstance(turn.checks, Mapping):
                    raise TypeError("Turn checks must be a mapping.")

                for name, expected in turn.checks.items():
                    if name not in cls.SUPPORTED_CHECKS:
                        raise ValueError(f"Unsupported conversation check: {name}")

                    if name in {"min_words", "max_words"}:
                        if (
                            isinstance(expected, bool)
                            or not isinstance(expected, int)
                            or expected < 0
                        ):
                            raise ValueError(f"{name} must be a non-negative integer.")

                    elif name in {"required_terms", "required_phrases"}:
                        if (
                            not isinstance(expected, (list, tuple))
                            or not expected
                            or any(
                                not isinstance(item, str) or not item
                                for item in expected
                            )
                        ):
                            raise ValueError(
                                f"{name} must be a non-empty list or tuple of strings."
                            )

                    elif name == "ends_with_question":
                        if not isinstance(expected, bool):
                            raise ValueError(
                                "ends_with_question must be a boolean."
                            )

        return scenarios

    @staticmethod
    def _check_response(response, checks):
        normalized = response.casefold()
        words = re.findall(r"\b[\w']+\b", response, flags=re.UNICODE)
        word_count = len(words)
        criteria = []

        for name, expected in checks.items():
            passed = False
            observed = None

            if name == "min_words":
                observed = word_count
                passed = word_count >= expected

            elif name == "max_words":
                observed = word_count
                passed = word_count <= expected

            elif name == "required_terms":
                missing = [
                    term for term in expected
                    if re.search(
                        rf"(?<!\w){re.escape(term.casefold())}(?!\w)",
                        normalized,
                    ) is None
                ]
                observed = {"missing": missing}
                passed = not missing

            elif name == "required_phrases":
                missing = [
                    phrase for phrase in expected
                    if phrase.casefold() not in normalized
                ]
                observed = {"missing": missing}
                passed = not missing

            elif name == "ends_with_question":
                observed = response.rstrip().endswith("?")
                passed = observed is expected

            criteria.append({
                "check": name,
                "expected": expected,
                "observed": observed,
                "passed": passed,
            })

        passed_checks = sum(item["passed"] for item in criteria)
        total_checks = len(criteria)

        return {
            "criteria": criteria,
            "passed_checks": passed_checks,
            "total_checks": total_checks,
            "compliance_score": (
                passed_checks / total_checks if total_checks else None
            ),
            "compliant": (
                passed_checks == total_checks if total_checks else None
            ),
            "word_count": word_count,
        }

    def evaluate(self, generator, scenarios=None):
        if not callable(getattr(generator, "generate_text", None)):
            raise TypeError("generator must provide a callable generate_text method.")

        if scenarios is None:
            scenarios = DEFAULT_CONVERSATION_SCENARIOS

        scenarios = self._validate_scenarios(scenarios)

        results = []
        category_scores = defaultdict(list)
        total_checks = 0
        passed_checks = 0
        compliant_scenarios = 0
        total_turns = 0

        for scenario in scenarios:
            history = []
            turn_results = []
            scenario_passed = 0
            scenario_checks = 0

            for turn_index, turn in enumerate(scenario.turns, start=1):
                history.append(f"User: {turn.user_message}")

                prompt = (
                    "Continue the following conversation as the assistant. "
                    "Respond naturally and directly to the latest user message. "
                    "Use the conversation history when relevant. "
                    "Do not invent a different speaker.\n\n"
                    + "\n".join(history)
                    + "\nAssistant:"
                )

                if self.generation_config is None:
                    generated = generator.generate_text(prompt)
                else:
                    generated = generator.generate_text(
                        prompt, self.generation_config
                    )

                response = getattr(generated, "text", None)
                if not isinstance(response, str):
                    raise TypeError(
                        "generator.generate_text() must return an object "
                        "with a string .text attribute."
                    )

                checked = self._check_response(response, turn.checks)

                turn_result = {
                    "turn": turn_index,
                    "user_message": turn.user_message,
                    "response": response,
                    **checked,
                    "reference_answer": turn.reference_answer,
                    "conversation_quality": "not_assessed",
                }
                turn_results.append(turn_result)

                scenario_passed += checked["passed_checks"]
                scenario_checks += checked["total_checks"]
                total_turns += 1

                history.append(f"Assistant: {response}")

            scenario_score = (
                scenario_passed / scenario_checks if scenario_checks else None
            )
            category_scores[scenario.category].append(scenario_score)

            total_checks += scenario_checks
            passed_checks += scenario_passed

            if scenario_checks and scenario_passed == scenario_checks:
                compliant_scenarios += 1

            results.append({
                "case_id": scenario.case_id,
                "category": scenario.category,
                "description": scenario.description,
                "turn_count": len(turn_results),
                "passed_checks": scenario_passed,
                "total_checks": scenario_checks,
                "compliance_score": scenario_score,
                "compliant": (
                    scenario_passed == scenario_checks
                    if scenario_checks else None
                ),
                "conversation_quality": "not_assessed",
                "turns": turn_results,
            })

        categories = {}
        for category, scores in sorted(category_scores.items()):
            valid_scores = [score for score in scores if score is not None]
            categories[category] = {
                "scenarios": len(scores),
                "mean_compliance": (
                    sum(valid_scores) / len(valid_scores)
                    if valid_scores else None
                ),
            }

        return {
            "schema_version": 1,
            "benchmark": "agron2_english_conversation",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "generator": type(generator).__name__,
            "summary": {
                "total_scenarios": len(results),
                "total_turns": total_turns,
                "compliant_scenarios": compliant_scenarios,
                "scenario_compliance_rate": (
                    compliant_scenarios / len(results)
                ),
                "total_checks": total_checks,
                "passed_checks": passed_checks,
                "overall_compliance": (
                    passed_checks / total_checks if total_checks else None
                ),
                "conversation_quality": "not_assessed",
            },
            "categories": categories,
            "results": results,
        }

    @staticmethod
    def save_report(report, output_path):
        if not isinstance(report, Mapping):
            raise TypeError("report must be a mapping.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump(report, file, ensure_ascii=False, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, output_path)

        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

        return output_path

    def evaluate_and_save(self, generator, output_path, scenarios=None):
        report = self.evaluate(generator, scenarios=scenarios)
        self.save_report(report, output_path)
        return report
