import pytest

from core.algorithms.constraint_solving.heuristics import (
    degree_heuristic,
    least_constraining_value,
    minimum_remaining_values,
)
from core.algorithms.constraint_solving.interfaces import (
    Constraint,
    ConstraintProblem,
)


def test_mrv_selects_variable_with_smallest_domain():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2, 3),
            "B": (1, 2),
            "C": (1, 2, 3, 4),
        }
    )

    assert minimum_remaining_values(problem, {}) == "B"


def test_mrv_uses_reduced_domains():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2, 3),
            "B": (1, 2, 3),
        }
    )

    domains = {
        "A": (1, 2),
        "B": (3,),
    }

    assert minimum_remaining_values(problem, {}, domains) == "B"


def test_mrv_preserves_insertion_order_on_ties():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (3, 4),
        }
    )

    assert minimum_remaining_values(problem, {}) == "A"


def test_mrv_rejects_complete_assignment():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        minimum_remaining_values(problem, {"A": 1})


def test_degree_heuristic_counts_distinct_neighbors():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2),
            "C": (1, 2),
            "D": (1, 2),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
            Constraint(("A", "C"), lambda a: a["A"] != a["C"]),
            Constraint(("B", "D"), lambda a: a["B"] != a["D"]),
            Constraint(("C", "D"), lambda a: a["C"] != a["D"]),
        ),
    )

    assert degree_heuristic(problem, {}) == "A"


def test_degree_heuristic_ignores_assigned_neighbors():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2),
            "C": (1, 2),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
            Constraint(("A", "C"), lambda a: a["A"] != a["C"]),
        ),
    )

    assert degree_heuristic(problem, {"B": 1}) == "A"


def test_degree_heuristic_rejects_complete_assignment():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        degree_heuristic(problem, {"A": 1})


def test_lcv_prefers_value_that_removes_fewer_options():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2, 3),
            "B": (1, 2),
            "C": (1, 2, 3),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
            Constraint(("A", "C"), lambda a: a["A"] != a["C"]),
        ),
    )

    assert least_constraining_value(
        problem,
        "A",
        {},
    ) == (3, 1, 2)


def test_lcv_preserves_domain_order_when_scores_tie():
    problem = ConstraintProblem(
        domains={
            "A": (3, 1, 2),
            "B": (1, 2, 3),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
        ),
    )

    assert least_constraining_value(problem, "A", {}) == (3, 1, 2)


def test_lcv_uses_reduced_domains():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2, 3),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
        ),
    )

    domains = {
        "A": (1, 2),
        "B": (1,),
    }

    assert least_constraining_value(
        problem,
        "A",
        {},
        domains,
    ) == (2, 1)


def test_lcv_places_values_with_no_support_last():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1,),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
        ),
    )

    assert least_constraining_value(problem, "A", {}) == (2, 1)


def test_lcv_rejects_unknown_variable():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        least_constraining_value(problem, "B", {})


def test_lcv_rejects_assigned_variable():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        least_constraining_value(problem, "A", {"A": 1})


def test_lcv_rejects_complete_assignment():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        least_constraining_value(problem, "A", {"A": 1})
