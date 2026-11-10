from __future__ import annotations

import pytest

from core.algorithms.constraint_solving.backtracking import (
    backtracking_search,
)
from core.algorithms.constraint_solving.interfaces import (
    Constraint,
    ConstraintProblem,
)


def make_map_coloring_problem() -> ConstraintProblem:
    regions = ("WA", "NT", "SA", "Q", "NSW", "V", "T")
    neighbors = (
        ("WA", "NT"),
        ("WA", "SA"),
        ("NT", "SA"),
        ("NT", "Q"),
        ("SA", "Q"),
        ("SA", "NSW"),
        ("SA", "V"),
        ("Q", "NSW"),
        ("NSW", "V"),
    )

    constraints = tuple(
        Constraint(
            scope=(left, right),
            predicate=lambda assignment, a=left, b=right: (
                assignment[a] != assignment[b]
            ),
            name=f"{left}!={right}",
        )
        for left, right in neighbors
    )

    return ConstraintProblem(
        domains={region: ("red", "green", "blue") for region in regions},
        constraints=constraints,
    )


def test_solves_map_coloring_problem():
    problem = make_map_coloring_problem()

    result = backtracking_search(problem)

    assert result.solved
    assert result.assignment is not None
    assert problem.is_solution(result.assignment)
    assert result.explored_nodes > 0
    assert result.algorithm == "backtracking"


def test_returns_failure_for_unsatisfiable_problem():
    problem = ConstraintProblem(
        domains={"A": (1,), "B": (1,)},
        constraints=(
            Constraint(
                scope=("A", "B"),
                predicate=lambda assignment: (
                    assignment["A"] != assignment["B"]
                ),
            ),
        ),
    )

    result = backtracking_search(problem)

    assert not result.solved
    assert result.assignment is None
    assert result.explored_nodes > 0
    assert result.backtracks > 0


def test_supports_default_variable_ordering():
    problem = make_map_coloring_problem()

    result = backtracking_search(problem, variable_ordering="default")

    assert result.solved
    assert problem.is_solution(result.assignment)


@pytest.mark.parametrize("strategy", ["mrv", "degree"])
def test_supports_builtin_variable_orderings(strategy):
    problem = make_map_coloring_problem()

    result = backtracking_search(problem, variable_ordering=strategy)

    assert result.solved
    assert problem.is_solution(result.assignment)


def test_custom_variable_selector_is_used():
    problem = make_map_coloring_problem()
    selected = []

    def selector(problem, assignment, domains):
        variable = next(
            variable
            for variable in reversed(problem.variables)
            if variable not in assignment
        )
        selected.append(variable)
        return variable

    result = backtracking_search(
        problem,
        variable_selector=selector,
    )

    assert result.solved
    assert selected
    assert selected[0] == "T"


def test_custom_value_ordering_is_used():
    problem = ConstraintProblem(
        domains={"A": (1, 2, 3)},
        constraints=(),
    )
    observed = []

    def ordering(problem, variable, values, assignment):
        observed.append(variable)
        return tuple(reversed(values))

    result = backtracking_search(problem, value_ordering=ordering)

    assert result.solved
    assert result.assignment == {"A": 3}
    assert observed == ["A"]


def test_custom_value_ordering_must_preserve_domain_values():
    problem = ConstraintProblem(domains={"A": (1, 2)}, constraints=())

    with pytest.raises(ValueError):
        backtracking_search(
            problem,
            value_ordering=lambda problem, variable, values, assignment: (1, 1),
        )


def test_node_limit_stops_search():
    problem = make_map_coloring_problem()

    result = backtracking_search(problem, max_nodes=1)

    assert not result.solved
    assert result.explored_nodes == 1
    assert result.assignment is None
    assert result.limit_reached


def test_rejects_invalid_problem():
    with pytest.raises(TypeError):
        backtracking_search("not a problem")


@pytest.mark.parametrize("strategy", ["random", "MRV", ""])
def test_rejects_unknown_variable_ordering(strategy):
    with pytest.raises(ValueError):
        backtracking_search(
            make_map_coloring_problem(),
            variable_ordering=strategy,
        )


def test_rejects_non_callable_variable_selector():
    with pytest.raises(TypeError):
        backtracking_search(
            make_map_coloring_problem(),
            variable_selector="not callable",
        )


def test_rejects_unknown_value_ordering_string():
    with pytest.raises(ValueError, match="None, 'lcv', or callable"):
        backtracking_search(
            make_map_coloring_problem(),
            value_ordering="not callable",
        )


@pytest.mark.parametrize("invalid", [123, [], {}])
def test_rejects_non_callable_value_ordering(invalid):
    with pytest.raises(TypeError, match="must be None, 'lcv', or callable"):
        backtracking_search(
            make_map_coloring_problem(),
            value_ordering=invalid,
        )


@pytest.mark.parametrize("limit", [0, -1])
def test_rejects_non_positive_node_limit(limit):
    with pytest.raises(ValueError):
        backtracking_search(make_map_coloring_problem(), max_nodes=limit)


@pytest.mark.parametrize("limit", [True, 1.5, "10"])
def test_rejects_non_integer_node_limit(limit):
    with pytest.raises(TypeError):
        backtracking_search(make_map_coloring_problem(), max_nodes=limit)


def test_empty_problem_is_solved():
    problem = ConstraintProblem(domains={}, constraints=())

    result = backtracking_search(problem)

    assert result.solved
    assert result.assignment == {}
    assert result.explored_nodes == 0


def test_variable_selector_cannot_mutate_assignment():
    problem = ConstraintProblem(
        domains={"A": (1, 2), "B": (1, 2)},
        constraints=(),
    )

    def selector(problem, assignment, domains):
        with pytest.raises(TypeError):
            assignment["B"] = 99
        return "A" if "A" not in assignment else "B"

    result = backtracking_search(problem, variable_selector=selector)

    assert result.solved
    assert result.assignment == {"A": 1, "B": 1}


def test_variable_selector_cannot_mutate_domains():
    problem = ConstraintProblem(domains={"A": (1, 2)}, constraints=())

    def selector(problem, assignment, domains):
        with pytest.raises(TypeError):
            domains["A"] = (99,)
        return "A"

    result = backtracking_search(problem, variable_selector=selector)

    assert result.solved
    assert result.assignment == {"A": 1}


def test_value_ordering_cannot_mutate_assignment():
    problem = ConstraintProblem(
        domains={"A": (1,), "B": (2,)},
        constraints=(),
    )

    def ordering(problem, variable, values, assignment):
        if variable == "B":
            assert assignment["A"] == 1
            with pytest.raises(TypeError):
                assignment["A"] = 99
        return values

    result = backtracking_search(problem, value_ordering=ordering)

    assert result.solved
    assert result.assignment == {"A": 1, "B": 2}


@pytest.mark.parametrize("invalid", [None, 123, [], {}])
def test_variable_selector_rejects_invalid_return_values(invalid):
    problem = ConstraintProblem(domains={"A": (1,)}, constraints=())

    with pytest.raises(ValueError, match="unassigned problem variable"):
        backtracking_search(
            problem,
            variable_selector=lambda problem, assignment, domains: invalid,
        )


def test_variable_ordering_requires_string():
    with pytest.raises(TypeError, match="must be a string"):
        backtracking_search(
            make_map_coloring_problem(),
            variable_ordering=None,
        )


def test_value_ordering_rejects_unhashable_values():
    problem = ConstraintProblem(domains={"A": (1, 2)}, constraints=())

    with pytest.raises(ValueError, match="every domain value exactly once"):
        backtracking_search(
            problem,
            value_ordering=lambda problem, variable, values, assignment: ([1], [2]),
        )


def test_forward_checking_solves_map_coloring_problem():
    problem = ConstraintProblem(
        domains={
            "A": ("red", "green", "blue"),
            "B": ("red", "green", "blue"),
            "C": ("red", "green", "blue"),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
            Constraint(("B", "C"), lambda a: a["B"] != a["C"]),
            Constraint(("A", "C"), lambda a: a["A"] != a["C"]),
        ),
    )

    result = backtracking_search(problem, forward_checking=True)

    assert result.solved
    assert problem.is_solution(result.assignment)
    assert result.algorithm == "backtracking+forward_checking"


def test_forward_checking_uses_reduced_domains_for_variable_selection():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
        ),
    )

    observed = []

    def selector(problem, assignment, domains):
        if assignment == {"A": 1}:
            observed.append(domains["B"])
            return "B"
        return "A"

    result = backtracking_search(
        problem,
        variable_selector=selector,
        value_ordering=lambda problem, variable, values, assignment: (
            (1, 2) if variable == "A" else values
        ),
        forward_checking=True,
    )

    assert result.solved
    assert observed == [(2,)]


def test_forward_checking_restores_domains_after_failed_branch():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2),
            "C": (2,),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
            Constraint(("B", "C"), lambda a: a["B"] != a["C"]),
        ),
    )

    result = backtracking_search(
        problem,
        forward_checking=True,
    )

    assert result.solved
    assert result.assignment == {"A": 2, "B": 1, "C": 2}
    assert problem.is_solution(result.assignment)


def test_forward_checking_rejects_non_boolean_argument():
    problem = ConstraintProblem(domains={"A": (1, 2)})

    with pytest.raises(TypeError):
        backtracking_search(problem, forward_checking="yes")


def test_forward_checking_respects_node_limit():
    problem = ConstraintProblem(
        domains={
            "A": (1, 2),
            "B": (1, 2),
        },
        constraints=(
            Constraint(("A", "B"), lambda a: a["A"] != a["B"]),
        ),
    )

    result = backtracking_search(
        problem,
        forward_checking=True,
        max_nodes=1,
    )

    assert not result.solved
    assert result.limit_reached
    assert result.explored_nodes == 1
