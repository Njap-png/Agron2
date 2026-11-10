"""Sound propositional inference rules and entailment checking."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Iterable, Mapping

from core.algorithms.symbolic_reasoning.expressions import (
    And,
    Equivalent,
    Implies,
    LogicExpression,
    Not,
    Or,
)


@dataclass(frozen=True)
class InferenceStep:
    """A recorded application of a logical inference rule."""

    rule: str
    premises: tuple[LogicExpression, ...]
    conclusion: LogicExpression


def _validate_premises(
    premises: Iterable[LogicExpression],
) -> tuple[LogicExpression, ...]:
    if isinstance(premises, (str, bytes)):
        raise TypeError("premises must be an iterable of logic expressions.")

    try:
        result = tuple(premises)
    except TypeError as exc:
        raise TypeError("premises must be iterable.") from exc

    if not all(isinstance(item, LogicExpression) for item in result):
        raise TypeError("Every premise must be a LogicExpression.")

    return result


def _complementary(left: LogicExpression, right: LogicExpression) -> bool:
    return (
        isinstance(left, Not) and left.operand == right
    ) or (
        isinstance(right, Not) and right.operand == left
    )


def _flatten_or(expression: LogicExpression) -> tuple[LogicExpression, ...]:
    if isinstance(expression, Or):
        return (
            _flatten_or(expression.left)
            + _flatten_or(expression.right)
        )
    return (expression,)


def _make_disjunction(
    expressions: tuple[LogicExpression, ...],
) -> LogicExpression:
    if not expressions:
        raise ValueError("A disjunction requires at least one expression.")

    result = expressions[0]

    for expression in expressions[1:]:
        result = Or(result, expression)

    return result


def apply_inference_rules(
    premises: Iterable[LogicExpression],
) -> list[InferenceStep]:
    """
    Apply sound inference rules once to the supplied premises.

    Supported rules:
        - Modus ponens
        - Modus tollens
        - Conjunction introduction
        - Disjunctive syllogism
        - Resolution
    """
    items = _validate_premises(premises)
    steps: list[InferenceStep] = []
    seen: set[tuple[str, LogicExpression]] = set()

    def record(
        rule: str,
        used: tuple[LogicExpression, ...],
        conclusion: LogicExpression,
    ) -> None:
        key = (rule, conclusion)
        if key not in seen:
            seen.add(key)
            steps.append(InferenceStep(rule, used, conclusion))

    # Modus ponens and modus tollens.
    for implication in items:
        if not isinstance(implication, Implies):
            continue

        for premise in items:
            if premise == implication.left:
                record(
                    "modus_ponens",
                    (implication, premise),
                    implication.right,
                )

            if (
                isinstance(premise, Not)
                and premise.operand == implication.right
            ):
                record(
                    "modus_tollens",
                    (implication, premise),
                    Not(implication.left),
                )

    # Conjunction introduction.
    for index, left in enumerate(items):
        for right in items[index + 1:]:
            record(
                "conjunction_introduction",
                (left, right),
                And(left, right),
            )

    # Disjunctive syllogism and resolution.
    for index, left in enumerate(items):
        for right in items[index + 1:]:
            left_literals = _flatten_or(left)
            right_literals = _flatten_or(right)

            for literal in left_literals:
                for other in right_literals:
                    if not _complementary(literal, other):
                        continue

                    remaining = tuple(
                        item for item in left_literals if item != literal
                    ) + tuple(
                        item for item in right_literals if item != other
                    )

                    if not remaining:
                        continue

                    conclusion = _make_disjunction(remaining)

                    rule = (
                        "disjunctive_syllogism"
                        if len(left_literals) == 2
                        and len(right_literals) == 1
                        or len(left_literals) == 1
                        and len(right_literals) == 2
                        else "resolution"
                    )

                    record(rule, (left, right), conclusion)

    return steps


def entails(
    premises: Iterable[LogicExpression],
    conclusion: LogicExpression,
    max_variables: int = 16,
) -> bool:
    """
    Determine whether premises logically entail a conclusion.

    Entailment holds when every truth assignment satisfying all premises
    also satisfies the conclusion.
    """
    items = _validate_premises(premises)

    if not isinstance(conclusion, LogicExpression):
        raise TypeError("conclusion must be a LogicExpression.")

    if (
        isinstance(max_variables, bool)
        or not isinstance(max_variables, int)
        or max_variables < 0
    ):
        raise ValueError("max_variables must be a non-negative integer.")

    variables = sorted(
        set(conclusion.variables()).union(
            *(item.variables() for item in items)
        )
    )

    if len(variables) > max_variables:
        raise ValueError(
            f"Reasoning requires {len(variables)} variables; "
            f"the configured limit is {max_variables}."
        )

    for values in product((False, True), repeat=len(variables)):
        assignment: Mapping[str, bool] = MappingProxyType(
            dict(zip(variables, values))
        )

        if all(item.evaluate(assignment) for item in items):
            if not conclusion.evaluate(assignment):
                return False

    return True
