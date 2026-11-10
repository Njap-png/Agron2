import pytest

from core.algorithms.constraint_solving.interfaces import (
    Constraint,
    ConstraintProblem,
)
from core.algorithms.constraint_solving.propagation import forward_check


def test_forward_check_prunes_binary_constraint():
    problem = ConstraintProblem(
        domains={"A": ("red", "blue"), "B": ("red", "blue")},
        constraints=(
            Constraint(
                ("A", "B"),
                lambda a: a["A"] != a["B"],
            ),
        ),
    )

    result = forward_check(problem, {"A": "red"})

    assert result is not None
    assert result["A"] == ("red",)
    assert result["B"] == ("blue",)


def test_forward_check_supports_ternary_constraints():
    problem = ConstraintProblem(
        domains={
            "A": (1,),
            "B": (1, 2),
            "C": (1, 2),
        },
        constraints=(
            Constraint(
                ("A", "B", "C"),
                lambda a: a["A"] + a["B"] + a["C"] == 5,
            ),
        ),
    )

    result = forward_check(problem, {"A": 1})

    assert result is not None
    assert result["B"] == (2,)
    assert result["C"] == (2,)


def test_forward_check_supports_four_variable_constraints():
    problem = ConstraintProblem(
        domains={
            "A": (1,),
            "B": (1, 2),
            "C": (1, 2),
            "D": (1, 2),
        },
        constraints=(
            Constraint(
                ("A", "B", "C", "D"),
                lambda a: sum(a.values()) == 7,
            ),
        ),
    )

    result = forward_check(problem, {"A": 1})

    assert result is not None
    assert result["B"] == (2,)
    assert result["C"] == (2,)
    assert result["D"] == (2,)


def test_forward_check_returns_none_when_no_support_exists():
    problem = ConstraintProblem(
        domains={
            "A": (1,),
            "B": (1, 2),
            "C": (1, 2),
        },
        constraints=(
            Constraint(
                ("A", "B", "C"),
                lambda a: a["A"] + a["B"] + a["C"] == 100,
            ),
        ),
    )

    assert forward_check(problem, {"A": 1}) is None


def test_forward_check_detects_violated_unary_constraint():
    problem = ConstraintProblem(
        domains={"A": (1, 2)},
        constraints=(
            Constraint(("A",), lambda a: a["A"] == 1),
        ),
    )

    assert forward_check(problem, {"A": 2}) is None


def test_forward_check_respects_reduced_domains():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2, 3),
        },
        constraints=(
            Constraint(
                ("A", "B"),
                lambda a: a["A"] != a["B"],
            ),
        ),
    )

    result = forward_check(
        problem,
        {"A": 1},
        domains={"A": (1,), "B": (1, 2)},
    )

    assert result is not None
    assert result["B"] == (2,)


def test_forward_check_does_not_modify_original_domains():
    problem = ConstraintProblem(
        domains={
            "A": ("red", "blue"),
            "B": ("red", "blue"),
        },
        constraints=(
            Constraint(
                ("A", "B"),
                lambda a: a["A"] != a["B"],
            ),
        ),
    )

    original_domains = dict(problem.domains)

    result = forward_check(problem, {"A": "red"})

    assert result is not None
    assert dict(problem.domains) == original_domains
    assert problem.domains["B"] == ("red", "blue")


def test_forward_check_returns_immutable_domains():
    problem = ConstraintProblem(
        domains={"A": (1, 2)},
    )

    result = forward_check(problem, {})

    assert result is not None

    with pytest.raises(TypeError):
        result["A"] = (3,)


def test_forward_check_without_relevant_constraints():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2),
            "C": (1, 2),
        },
        constraints=(
            Constraint(
                ("A", "B"),
                lambda a: a["A"] != a["B"],
            ),
        ),
    )

    result = forward_check(problem, {"C": 1})

    assert result is not None
    assert result["A"] == (1, 2)
    assert result["B"] == (1, 2)
    assert result["C"] == (1,)


def test_empty_assignment_preserves_domains():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2),
        },
        constraints=(
            Constraint(
                ("A", "B"),
                lambda a: a["A"] != a["B"],
            ),
        ),
    )

    result = forward_check(problem, {})

    assert result is not None
    assert result["A"] == (1, 2)
    assert result["B"] == (1, 2)


def test_forward_check_rejects_non_problem():
    with pytest.raises(TypeError):
        forward_check(None, {})


def test_forward_check_rejects_non_mapping_assignment():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(TypeError):
        forward_check(problem, [("A", 1)])


def test_forward_check_rejects_unknown_assignment_variable():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        forward_check(problem, {"B": 1})


def test_forward_check_rejects_missing_domain_variables():
    problem = ConstraintProblem(
        domains={"A": (1, 2), "B": (1, 2)},
    )

    with pytest.raises(ValueError):
        forward_check(problem, {}, domains={"A": (1, 2)})


def test_forward_check_rejects_unknown_domain_variables():
    problem = ConstraintProblem(
        domains={"A": (1, 2)},
    )

    with pytest.raises(ValueError):
        forward_check(
            problem,
            {},
            domains={"A": (1, 2), "B": (1,)},
        )


def test_forward_check_rejects_empty_reduced_domain():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        forward_check(problem, {}, domains={"A": ()})


def test_forward_check_rejects_values_outside_original_domain():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        forward_check(problem, {}, domains={"A": (3,)})


def test_forward_check_rejects_duplicate_reduced_values():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(ValueError):
        forward_check(problem, {}, domains={"A": (1, 1)})


def test_forward_check_rejects_non_mapping_domains():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(TypeError):
        forward_check(problem, {}, domains=[("A", (1, 2))])
