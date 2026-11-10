import pytest

from core.algorithms.constraint_solving.interfaces import (
    CSPResult,
    Constraint,
    ConstraintProblem,
)


def make_inequality_problem():
    constraint = Constraint(
        scope=("A", "B"),
        predicate=lambda assignment: assignment["A"] != assignment["B"],
        name="A must differ from B",
    )
    return ConstraintProblem(
        domains={"A": [1, 2], "B": [1, 2]},
        constraints=(constraint,),
    )


def test_constraint_problem_creation():
    problem = make_inequality_problem()

    assert problem.variables == ("A", "B")
    assert problem.domains["A"] == (1, 2)
    assert len(problem.constraints) == 1


def test_domains_are_immutable():
    problem = make_inequality_problem()

    with pytest.raises(TypeError):
        problem.domains["A"] = (3,)


def test_constraint_problem_is_immutable():
    problem = make_inequality_problem()

    with pytest.raises(AttributeError):
        problem.constraints = ()


def test_domains_are_normalized_to_tuples():
    problem = ConstraintProblem(domains={"X": [1, 2, 3]})

    assert problem.domains["X"] == (1, 2, 3)
    assert isinstance(problem.domains["X"], tuple)


@pytest.mark.parametrize("domains", [None, [], "invalid"])
def test_problem_rejects_invalid_domains_container(domains):
    with pytest.raises(TypeError):
        ConstraintProblem(domains=domains)


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_problem_rejects_invalid_variable_names(name):
    with pytest.raises(ValueError):
        ConstraintProblem(domains={name: [1, 2]})


@pytest.mark.parametrize("domain", [[], (), iter(())])
def test_problem_rejects_empty_domains(domain):
    with pytest.raises(ValueError, match="cannot be empty"):
        ConstraintProblem(domains={"X": domain})


def test_problem_rejects_string_domain():
    with pytest.raises(TypeError):
        ConstraintProblem(domains={"X": "abc"})


def test_problem_rejects_non_iterable_domain():
    with pytest.raises(TypeError):
        ConstraintProblem(domains={"X": 123})


def test_problem_rejects_unhashable_domain_values():
    with pytest.raises(TypeError, match="hashable"):
        ConstraintProblem(domains={"X": [[1], [2]]})


def test_problem_rejects_duplicate_domain_values():
    with pytest.raises(ValueError, match="duplicate"):
        ConstraintProblem(domains={"X": [1, 1]})


def test_constraint_creation():
    constraint = Constraint(
        scope=["X", "Y"],
        predicate=lambda assignment: assignment["X"] < assignment["Y"],
    )

    assert constraint.scope == ("X", "Y")
    assert constraint.name == "constraint"


def test_constraint_scope_is_immutable():
    constraint = Constraint(
        scope=["X", "Y"],
        predicate=lambda assignment: True,
    )

    assert isinstance(constraint.scope, tuple)


def test_constraint_rejects_empty_scope():
    with pytest.raises(ValueError):
        Constraint(scope=(), predicate=lambda assignment: True)


def test_constraint_rejects_duplicate_scope_variables():
    with pytest.raises(ValueError, match="duplicates"):
        Constraint(
            scope=("X", "X"),
            predicate=lambda assignment: True,
        )


def test_constraint_rejects_invalid_scope():
    with pytest.raises(ValueError):
        Constraint(
            scope=("X", ""),
            predicate=lambda assignment: True,
        )


def test_constraint_requires_callable_predicate():
    with pytest.raises(TypeError):
        Constraint(scope=("X",), predicate=None)


def test_constraint_requires_valid_name():
    with pytest.raises(ValueError):
        Constraint(
            scope=("X",),
            predicate=lambda assignment: True,
            name=" ",
        )


def test_problem_rejects_non_constraint_entries():
    with pytest.raises(TypeError):
        ConstraintProblem(
            domains={"X": [1]},
            constraints=("invalid",),
        )


def test_problem_rejects_unknown_constraint_variables():
    constraint = Constraint(
        scope=("X", "Y"),
        predicate=lambda assignment: True,
    )

    with pytest.raises(ValueError, match="unknown variables"):
        ConstraintProblem(
            domains={"X": [1]},
            constraints=(constraint,),
        )


def test_constraint_satisfaction():
    problem = make_inequality_problem()

    assert problem.constraints[0].is_satisfied({"A": 1, "B": 2})
    assert not problem.constraints[0].is_satisfied({"A": 1, "B": 1})


def test_constraint_rejects_non_mapping_assignment():
    constraint = Constraint(
        scope=("X",),
        predicate=lambda assignment: True,
    )

    with pytest.raises(TypeError):
        constraint.is_satisfied(None)


def test_constraint_rejects_missing_variables():
    constraint = Constraint(
        scope=("X", "Y"),
        predicate=lambda assignment: True,
    )

    with pytest.raises(ValueError, match="missing variables"):
        constraint.is_satisfied({"X": 1})


def test_constraint_rejects_non_boolean_result():
    constraint = Constraint(
        scope=("X",),
        predicate=lambda assignment: 1,
    )

    with pytest.raises(TypeError, match="boolean"):
        constraint.is_satisfied({"X": 1})


def test_partial_assignment_is_consistent():
    problem = make_inequality_problem()

    assert problem.is_consistent({"A": 1})


def test_consistent_complete_assignment():
    problem = make_inequality_problem()

    assert problem.is_solution({"A": 1, "B": 2})


def test_inconsistent_complete_assignment():
    problem = make_inequality_problem()

    assert not problem.is_consistent({"A": 1, "B": 1})


def test_solution_rejects_incomplete_assignment():
    problem = make_inequality_problem()

    with pytest.raises(ValueError, match="Incomplete"):
        problem.is_solution({"A": 1})


def test_assignment_rejects_unknown_variables():
    problem = make_inequality_problem()

    with pytest.raises(ValueError, match="unknown variables"):
        problem.validate_assignment({"C": 1})


def test_assignment_rejects_values_outside_domain():
    problem = make_inequality_problem()

    with pytest.raises(ValueError, match="outside the domain"):
        problem.validate_assignment({"A": 3})


def test_assignment_rejects_unhashable_values():
    problem = make_inequality_problem()

    with pytest.raises(TypeError, match="hashable"):
        problem.validate_assignment({"A": [1]})


def test_assignment_requires_mapping():
    problem = make_inequality_problem()

    with pytest.raises(TypeError):
        problem.validate_assignment(None)


def test_csp_result_success():
    result = CSPResult(
        solved=True,
        assignment={"A": 1},
        explored_nodes=3,
        backtracks=1,
        algorithm="backtracking",
    )

    assert result.solved
    assert result.assignment["A"] == 1


def test_csp_result_assignment_is_immutable():
    result = CSPResult(
        solved=True,
        assignment={"A": 1},
        explored_nodes=1,
        backtracks=0,
        algorithm="backtracking",
    )

    with pytest.raises(TypeError):
        result.assignment["A"] = 2


def test_csp_result_failure():
    result = CSPResult(
        solved=False,
        assignment=None,
        explored_nodes=5,
        backtracks=5,
        algorithm="backtracking",
    )

    assert not result.solved
    assert result.assignment is None


def test_failed_result_rejects_assignment():
    with pytest.raises(ValueError):
        CSPResult(
            solved=False,
            assignment={},
            explored_nodes=0,
            backtracks=0,
            algorithm="backtracking",
        )


def test_successful_result_requires_assignment():
    with pytest.raises(ValueError):
        CSPResult(
            solved=True,
            assignment=None,
            explored_nodes=0,
            backtracks=0,
            algorithm="backtracking",
        )


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_csp_result_rejects_invalid_node_counts(value):
    with pytest.raises((TypeError, ValueError)):
        CSPResult(
            solved=False,
            assignment=None,
            explored_nodes=value,
            backtracks=0,
            algorithm="backtracking",
        )


def test_csp_result_rejects_empty_algorithm_name():
    with pytest.raises(ValueError):
        CSPResult(
            solved=False,
            assignment=None,
            explored_nodes=0,
            backtracks=0,
            algorithm=" ",
        )

def test_csp_result_limit_reached():
    result = CSPResult(
        solved=False,
        assignment=None,
        explored_nodes=3,
        backtracks=0,
        algorithm="backtracking",
        limit_reached=True,
    )

    assert not result.solved
    assert result.limit_reached
    assert result.assignment is None


def test_csp_result_rejects_non_boolean_limit_reached():
    with pytest.raises(TypeError, match="limit_reached"):
        CSPResult(
            solved=False,
            assignment=None,
            explored_nodes=0,
            backtracks=0,
            algorithm="backtracking",
            limit_reached=1,
        )


def test_csp_result_rejects_solved_result_with_limit_reached():
    with pytest.raises(ValueError, match="successful result"):
        CSPResult(
            solved=True,
            assignment={"A": 1},
            explored_nodes=1,
            backtracks=0,
            algorithm="backtracking",
            limit_reached=True,
        )
