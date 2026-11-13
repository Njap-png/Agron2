"""Objective instruction-following evaluation for Agron 2.0."""

import json
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from core.generation.config import GenerationConfig


@dataclass(frozen=True)
class InstructionCase:
    """One instruction-following benchmark case."""

    case_id: str
    category: str
    prompt: str
    checks: Mapping[str, Any]
    reference_answer: str = ""


DEFAULT_INSTRUCTION_CASES = (
    InstructionCase(
        "direct_01", "direct_questions",
        "What is 2 + 2? Give the numerical answer.",
        {"required_terms": ["4"]},
        "4",
    ),
    InstructionCase(
        "direct_02", "direct_questions",
        "What planet do humans live on? Answer directly.",
        {"required_terms": ["Earth"]},
        "Earth",
    ),
    InstructionCase(
        "explain_01", "explanations",
        "Explain what a CPU does using simple language.",
        {"min_words": 8, "required_terms": ["processor"]},
        "A CPU, or central processing unit, executes instructions and processes data.",
    ),
    InstructionCase(
        "explain_02", "explanations",
        "Explain why water is important for human life in simple language.",
        {"min_words": 8, "required_terms": ["water"]},
        "Water supports essential processes in the human body.",
    ),
    InstructionCase(
        "format_01", "formatting",
        "List exactly three benefits of regular exercise as bullet points.",
        {"bullet_count": 3},
        "Exercise supports physical health, mental well-being, and fitness.",
    ),
    InstructionCase(
        "format_02", "formatting",
        "Give exactly two advantages of learning programming as bullet points.",
        {"bullet_count": 2},
        "Programming develops problem-solving skills and enables software creation.",
    ),
    InstructionCase(
        "steps_01", "step_by_step",
        "Give exactly three numbered steps for safely saving a text file.",
        {"numbered_steps": 3},
        "1. Choose a filename. 2. Select a save location. 3. Save the file.",
    ),
    InstructionCase(
        "steps_02", "step_by_step",
        "Explain how to calculate the area of a rectangle in three numbered steps.",
        {"numbered_steps": 3},
        "1. Identify the length. 2. Identify the width. 3. Multiply length by width.",
    ),
    InstructionCase(
        "constraints_01", "constraints",
        "In no more than 20 words, explain what an algorithm is.",
        {"max_words": 20},
        "An algorithm is a finite sequence of steps used to solve a problem.",
    ),
    InstructionCase(
        "constraints_02", "constraints",
        "Include the exact phrase 'learning takes practice' in your response.",
        {"required_phrases": ["learning takes practice"]},
        "Learning takes practice.",
    ),
    InstructionCase(
        "programming_01", "programming",
        "Write a Python function named add_numbers that returns the sum of two arguments.",
        {"required_terms": ["def", "add_numbers", "return"], "contains_code": True},
        "def add_numbers(a, b):\n    return a + b",
    ),
    InstructionCase(
        "programming_02", "programming",
        "Write a Python function named is_even that returns True when an integer is even.",
        {"required_terms": ["def", "is_even", "return"], "contains_code": True},
        "def is_even(number):\n    return number % 2 == 0",
    ),
)


class InstructionFollowingEvaluator:
    """Evaluate measurable compliance with written instructions.

    This evaluator does not claim to determine factual correctness.
    Answer quality is deliberately left for separate human review.
    """

    SUPPORTED_CHECKS = {
        "min_words",
        "max_words",
        "required_terms",
        "required_phrases",
        "bullet_count",
        "numbered_steps",
        "contains_code",
    }

    def __init__(self, generation_config=None):
        if generation_config is None:
            generation_config = GenerationConfig(
                max_new_tokens=96,
                do_sample=False,
            )
        if not isinstance(generation_config, GenerationConfig):
            raise TypeError(
                "generation_config must be a GenerationConfig instance."
            )
        self.generation_config = generation_config

    @staticmethod
    def _validate_cases(cases):
        if isinstance(cases, (str, bytes, Mapping)):
            raise TypeError("cases must be an iterable of InstructionCase objects.")

        try:
            normalized = tuple(cases)
        except TypeError as exc:
            raise TypeError("cases must be iterable.") from exc

        if not normalized:
            raise ValueError("cases cannot be empty.")

        if any(not isinstance(case, InstructionCase) for case in normalized):
            raise TypeError("Every benchmark case must be an InstructionCase.")

        identifiers = [case.case_id for case in normalized]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Benchmark case IDs must be unique.")

        for case in normalized:
            if not isinstance(case.case_id, str) or not case.case_id.strip():
                raise ValueError("Every case must have a non-empty case_id.")
            if not isinstance(case.category, str) or not case.category.strip():
                raise ValueError(f"Case {case.case_id} has an invalid category.")
            if not isinstance(case.prompt, str) or not case.prompt.strip():
                raise ValueError(f"Case {case.case_id} has an empty prompt.")
            if not isinstance(case.checks, Mapping) or not case.checks:
                raise ValueError(
                    f"Case {case.case_id} must define at least one check."
                )

            unknown = set(case.checks) - InstructionFollowingEvaluator.SUPPORTED_CHECKS
            if unknown:
                raise ValueError(
                    f"Case {case.case_id} has unsupported checks: {sorted(unknown)}"
                )

            if not isinstance(case.reference_answer, str):
                raise TypeError("reference_answer must be a string.")

        return normalized

    @staticmethod
    def _word_count(text):
        return len(re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE))

    @staticmethod
    def _count_bullets(text):
        return len(re.findall(r"(?m)^\s*[-*?]\s+\S", text))

    @staticmethod
    def _count_numbered_steps(text):
        return len(re.findall(r"(?m)^\s*\d+[.)]\s+\S", text))

    @classmethod
    def _evaluate_case(cls, case, response):
        if not isinstance(response, str):
            raise TypeError("Generated response must be a string.")

        normalized = response.casefold()
        word_count = cls._word_count(response)
        criteria = []

        for check, expected in case.checks.items():
            passed = False
            observed = None

            if check == "min_words":
                if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
                    raise ValueError("min_words must be a non-negative integer.")
                observed = word_count
                passed = word_count >= expected

            elif check == "max_words":
                if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
                    raise ValueError("max_words must be a non-negative integer.")
                observed = word_count
                passed = word_count <= expected

            elif check in ("required_terms", "required_phrases"):
                if (
                    not isinstance(expected, (list, tuple))
                    or not expected
                    or any(not isinstance(item, str) or not item for item in expected)
                ):
                    raise ValueError(f"{check} must be a non-empty list of strings.")

                missing = [
                    item for item in expected
                    if (
                        re.search(
                            r"(?<!\w)" + re.escape(item.casefold()) + r"(?!\w)",
                            normalized,
                        ) is None
                        if check == "required_terms"
                        else item.casefold() not in normalized
                    )
                ]
                observed = {"missing": missing}
                passed = not missing

            elif check == "bullet_count":
                if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
                    raise ValueError("bullet_count must be a non-negative integer.")
                observed = cls._count_bullets(response)
                passed = observed == expected

            elif check == "numbered_steps":
                if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
                    raise ValueError("numbered_steps must be a non-negative integer.")
                observed = cls._count_numbered_steps(response)
                passed = observed == expected

            elif check == "contains_code":
                if not isinstance(expected, bool):
                    raise ValueError("contains_code must be a boolean.")
                observed = bool(re.search(r"```[\s\S]*?```", response))
                passed = observed == expected

            criteria.append({
                "check": check,
                "expected": expected,
                "observed": observed,
                "passed": passed,
            })

        passed_count = sum(item["passed"] for item in criteria)
        total_count = len(criteria)

        return {
            "criteria": criteria,
            "passed_checks": passed_count,
            "total_checks": total_count,
            "compliance_score": passed_count / total_count,
            "compliant": passed_count == total_count,
            "word_count": word_count,
        }

    def evaluate(self, generator, cases=None):
        """Generate responses and return a structured evaluation report."""
        if not callable(getattr(generator, "generate_text", None)):
            raise TypeError("generator must provide a callable generate_text method.")

        if cases is None:
            cases = DEFAULT_INSTRUCTION_CASES

        cases = self._validate_cases(cases)
        results = []
        category_scores = defaultdict(list)

        for case in cases:
            generated = generator.generate_text(
                case.prompt,
                self.generation_config,
            )
            response = getattr(generated, "text", None)

            if not isinstance(response, str):
                raise TypeError(
                    f"Generator returned an invalid response for {case.case_id}."
                )

            metrics = self._evaluate_case(case, response)
            category_scores[case.category].append(
                metrics["compliance_score"]
            )

            results.append({
                "case_id": case.case_id,
                "category": case.category,
                "prompt": case.prompt,
                "response": response,
                **metrics,
                "reference_answer": case.reference_answer,
                "answer_quality": "not_assessed",
            })

        total_checks = sum(item["total_checks"] for item in results)
        passed_checks = sum(item["passed_checks"] for item in results)
        total_cases = len(results)
        passed_cases = sum(item["compliant"] for item in results)

        categories = {
            category: {
                "cases": len(scores),
                "mean_compliance": sum(scores) / len(scores),
            }
            for category, scores in sorted(category_scores.items())
        }

        return {
            "schema_version": 1,
            "benchmark": "Agron 2.0 Basic Instruction Following",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "generator": type(generator).__name__,
            "summary": {
                "total_cases": total_cases,
                "compliant_cases": passed_cases,
                "case_compliance_rate": passed_cases / total_cases,
                "total_checks": total_checks,
                "passed_checks": passed_checks,
                "overall_compliance": (
                    passed_checks / total_checks if total_checks else 0.0
                ),
                "answer_quality": "not_assessed",
            },
            "categories": categories,
            "results": results,
        }

    @staticmethod
    def save_report(report, output_path):
        """Atomically save an evaluation report as UTF-8 JSON."""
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

    def evaluate_and_save(self, generator, output_path, cases=None):
        """Run the benchmark and save its report."""
        report = self.evaluate(generator, cases=cases)
        self.save_report(report, output_path)
        return report
