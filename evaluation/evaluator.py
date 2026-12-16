"""Unified coordinator for Agron2 evaluation benchmarks."""

from pathlib import Path

from evaluation.run_metadata import build_run_metadata

from evaluation.english_conversation import EnglishConversationEvaluator
from evaluation.instruction_following import InstructionFollowingEvaluator
from evaluation.mathematics_reasoning import MathematicsReasoningEvaluator
from evaluation.programming_cybersecurity import (
    ProgrammingCybersecurityEvaluator,
)


DEFAULT_EVALUATORS = {
    "english_conversation": EnglishConversationEvaluator,
    "instruction_following": InstructionFollowingEvaluator,
    "mathematics_reasoning": MathematicsReasoningEvaluator,
    "programming_cybersecurity": ProgrammingCybersecurityEvaluator,
}


class EvaluationSuite:
    """Run and save reports from the existing evaluation benchmarks."""

    def __init__(self, output_dir="evaluation/results", evaluators=None):
        self.output_dir = Path(output_dir)
        self.evaluators = (
            dict(DEFAULT_EVALUATORS) if evaluators is None
            else dict(evaluators)
        )

        if not self.evaluators:
            raise ValueError("At least one evaluator is required.")

        for name, evaluator_class in self.evaluators.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Evaluator names must be non-empty strings.")
            if not callable(evaluator_class):
                raise TypeError(f"Evaluator {name!r} must be callable.")

    def evaluate(self, generator, selected=None):
        """Run selected benchmarks and save their individual reports."""
        if not callable(getattr(generator, "generate_text", None)):
            raise TypeError(
                "generator must provide a callable generate_text method."
            )

        names = list(self.evaluators) if selected is None else list(selected)

        if not names:
            raise ValueError("No evaluation benchmarks were selected.")

        unknown = [name for name in names if name not in self.evaluators]
        if unknown:
            raise ValueError(f"Unknown evaluation benchmarks: {unknown}")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        reports = {}

        for name in names:
            evaluator = self.evaluators[name]()
            report = evaluator.evaluate(generator)
            report = dict(report)
            report["run_metadata"] = build_run_metadata(
                generator,
                generation_config=getattr(evaluator, "generation_config", None),
            )

            output_path = self.output_dir / f"agron2_{name}.json"
            evaluator.save_report(report, output_path)

            reports[name] = report

        return reports


def evaluate_all(generator, output_dir="evaluation/results"):
    """Convenience function for running all default benchmarks."""
    return EvaluationSuite(output_dir=output_dir).evaluate(generator)
