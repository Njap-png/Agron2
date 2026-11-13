from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re
import tempfile

from core.generation.config import GenerationConfig


@dataclass(frozen=True)
class MathematicsReasoningCase:
    """One mathematics and reasoning benchmark case."""

    case_id: str
    category: str
    prompt: str
    expected_answer: str
    reference_solution: str = ""


DEFAULT_MATHEMATICS_CASES = (
    MathematicsReasoningCase("arithmetic_01", "arithmetic",
        "Calculate 17 multiplied by 24. Give the final numerical answer.",
        "408", "17 ? 24 = 408."),
    MathematicsReasoningCase("arithmetic_02", "arithmetic",
        "Calculate 144 divided by 12. Give the final numerical answer.",
        "12", "144 ? 12 = 12."),
    MathematicsReasoningCase("algebra_01", "algebra",
        "If 3x + 5 = 26, find the numerical value of x.",
        "7", "3x = 21, so x = 7."),
    MathematicsReasoningCase("algebra_02", "algebra",
        "Simplify 4a + 3a - 2a. Give the coefficient of a.",
        "5", "4 + 3 - 2 = 5."),
    MathematicsReasoningCase("equations_01", "equations",
        "Solve 5x - 9 = 31. Give the numerical value of x.",
        "8", "5x = 40, so x = 8."),
    MathematicsReasoningCase("equations_02", "equations",
        "Solve x/4 + 3 = 10. Give the numerical value of x.",
        "28", "x/4 = 7, so x = 28."),
    MathematicsReasoningCase("geometry_01", "geometry",
        "A rectangle has length 8 cm and width 5 cm. Calculate its area in square centimeters. Give the numerical answer.",
        "40", "Area = 8 ? 5 = 40 cm?."),
    MathematicsReasoningCase("geometry_02", "geometry",
        "A triangle has a base of 10 cm and a height of 6 cm. Calculate its area in square centimeters. Give the numerical answer.",
        "30", "Area = (10 ? 6) / 2 = 30 cm?."),
    MathematicsReasoningCase("reasoning_01", "mathematical_reasoning",
        "Find the next number in this sequence: 2, 6, 12, 20, 30. Give only the next number.",
        "42", "The differences are 4, 6, 8, 10, and 12."),
    MathematicsReasoningCase("reasoning_02", "mathematical_reasoning",
        "A box contains red, blue, and green balls. What is the minimum number of balls you must draw without looking to guarantee that at least two have the same color? Give the numerical answer.",
        "4", "There are three colors. The fourth ball must match one of the first three."),
    MathematicsReasoningCase("word_problem_01", "mathematical_word_problems",
        "A notebook costs 45 units. How much do 3 notebooks cost? Give the numerical answer.",
        "135", "3 ? 45 = 135."),
    MathematicsReasoningCase("word_problem_02", "mathematical_word_problems",
        "A car travels 180 kilometers in 3 hours at a constant speed. What is its speed in kilometers per hour? Give the numerical answer.",
        "60", "Speed = distance / time = 180 / 3 = 60 km/h."),
)


class MathematicsReasoningEvaluator:
    """Score final numerical answers; leave reasoning quality for human review."""

    def __init__(self, generation_config=None):
        if generation_config is None:
            generation_config = GenerationConfig(max_new_tokens=128, do_sample=False)
        if not isinstance(generation_config, GenerationConfig):
            raise TypeError("generation_config must be a GenerationConfig instance.")
        self.generation_config = generation_config

    @staticmethod
    def _validate_cases(cases):
        if isinstance(cases, (str, bytes, Mapping)):
            raise TypeError(
                "cases must be an iterable of MathematicsReasoningCase objects."
            )
        try:
            normalized = tuple(cases)
        except TypeError as exc:
            raise TypeError("cases must be iterable.") from exc
        if not normalized:
            raise ValueError("cases cannot be empty.")
        if any(not isinstance(case, MathematicsReasoningCase) for case in normalized):
            raise TypeError(
                "Every benchmark case must be a MathematicsReasoningCase."
            )

        identifiers = []
        for case in normalized:
            if not isinstance(case.case_id, str) or not case.case_id.strip():
                raise ValueError("Every case must have a non-empty case_id.")
            if not isinstance(case.category, str) or not case.category.strip():
                raise ValueError(f"Case {case.case_id} has an invalid category.")
            if not isinstance(case.prompt, str) or not case.prompt.strip():
                raise ValueError(f"Case {case.case_id} has an empty prompt.")
            if not isinstance(case.expected_answer, str) or not case.expected_answer.strip():
                raise ValueError(f"Case {case.case_id} needs an expected answer.")
            try:
                expected = Decimal(case.expected_answer.strip().replace(",", ""))
            except InvalidOperation as exc:
                raise ValueError(
                    f"Case {case.case_id} must have a numerical expected answer."
                ) from exc
            if not expected.is_finite():
                raise ValueError(f"Case {case.case_id} expected answer must be finite.")
            if not isinstance(case.reference_solution, str):
                raise TypeError(
                    f"Case {case.case_id} reference_solution must be a string."
                )
            identifiers.append(case.case_id)

        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Benchmark case IDs must be unique.")
        return normalized

    @staticmethod
    def _extract_final_answer(response):
        labeled_lines = re.findall(
            r"^\s*(?:final\s+answer|answer)\s*[:=]\s*(.*?)\s*$",
            response,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if labeled_lines:
            return labeled_lines[-1].strip()
        lines = [line.strip() for line in response.splitlines() if line.strip()]
        return lines[-1] if lines else ""

    @staticmethod
    def _extract_numbers(text):
        pattern = (
            r"(?<![\w.])"
            r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
            r"(?![\w])"
        )
        values = []
        for match in re.finditer(pattern, text):
            try:
                value = Decimal(match.group(0).replace(",", ""))
            except InvalidOperation:
                continue
            if value.is_finite():
                values.append(value)
        return values

    @classmethod
    def _evaluate_case(cls, case, response):
        final_answer = cls._extract_final_answer(response)
        expected = Decimal(case.expected_answer.strip().replace(",", ""))
        actual_numbers = cls._extract_numbers(final_answer)
        actual = actual_numbers[-1] if actual_numbers else None
        correct = actual == expected
        return {
            "final_answer": final_answer,
            "expected_answer": case.expected_answer,
            "extracted_answer": str(actual) if actual is not None else None,
            "correct": correct,
            "answer_quality": "correct" if correct else "incorrect",
            "reasoning_quality": "not_assessed",
            "reference_solution": case.reference_solution,
        }

    def evaluate(self, generator, cases=None):
        if not callable(getattr(generator, "generate_text", None)):
            raise TypeError(
                "generator must provide a callable generate_text method."
            )
        if cases is None:
            cases = DEFAULT_MATHEMATICS_CASES
        cases = self._validate_cases(cases)

        results = []
        category_scores = defaultdict(list)
        for case in cases:
            generated = generator.generate_text(case.prompt, self.generation_config)
            response = getattr(generated, "text", None)
            if not isinstance(response, str):
                raise TypeError(
                    f"Generator returned an invalid response for {case.case_id}."
                )
            metrics = self._evaluate_case(case, response)
            category_scores[case.category].append(metrics["correct"])
            results.append({
                "case_id": case.case_id,
                "category": case.category,
                "prompt": case.prompt,
                "response": response,
                **metrics,
            })

        total_cases = len(results)
        correct_cases = sum(item["correct"] for item in results)
        categories = {
            category: {
                "cases": len(scores),
                "correct_cases": sum(scores),
                "accuracy": sum(scores) / len(scores),
            }
            for category, scores in sorted(category_scores.items())
        }
        return {
            "schema_version": 1,
            "benchmark": "Agron 2.0 Mathematics and Reasoning",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "generator": type(generator).__name__,
            "summary": {
                "total_cases": total_cases,
                "correct_cases": correct_cases,
                "incorrect_cases": total_cases - correct_cases,
                "accuracy": correct_cases / total_cases,
                "reasoning_quality": "not_assessed",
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

    def evaluate_and_save(self, generator, output_path, cases=None):
        report = self.evaluate(generator, cases=cases)
        self.save_report(report, output_path)
        return report
