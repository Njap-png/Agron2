import pytest

from core.algorithms.constraint_solving.sat import SATResult, solve_sat
from core.algorithms.symbolic_reasoning import (
    And,
    Constant,
    Equivalent,
    FALSE,
    Implies,
    Not,
    Or,
    TRUE,
    Variable,
    is_satisfiable,
)


def test_sat_finds_satisfying_assignment():
    p = Variable("P")
    q = Variable("Q")
    expression = p & q

    result = solve_sat(expression)

    assert result.status == "satisfiable"
    assert result.satisfiable is True
    assert expression.evaluate(result.assignment)


def test_sat_detects_unsatisfiable_expression():
    p = Variable("P")
    result = solve_sat(p & ~p)

    assert result.status == "unsatisfiable"
    assert result.satisfiable is False
    assert result.assignment is None


def test_sat_handles_true_constant():
    result = solve_sat(TRUE)

    assert result.status == "satisfiable"
    assert result.assignment == {}


def test_sat_handles_false_constant():
    result = solve_sat(FALSE)

    assert result.status == "unsatisfiable"
    assert result.assignment is None


def test_sat_handles_not():
    p = Variable("P")
    result = solve_sat(~p)

    assert result.status == "satisfiable"
    assert result.assignment["P"] is False


def test_sat_handles_and():
    p = Variable("P")
    q = Variable("Q")
    result = solve_sat(And(p, q))

    assert result.status == "satisfiable"
    assert result.assignment["P"] is True
    assert result.assignment["Q"] is True


def test_sat_handles_or():
    p = Variable("P")
    q = Variable("Q")
    result = solve_sat(Or(p, q))

    assert result.status == "satisfiable"
    assert (result.assignment["P"] or result.assignment["Q"])


def test_sat_handles_implication():
    p = Variable("P")
    q = Variable("Q")
    result = solve_sat(Implies(p, q) & p)

    assert result.status == "satisfiable"
    assert result.assignment["P"] is True
    assert result.assignment["Q"] is True


def test_sat_handles_equivalence():
    p = Variable("P")
    q = Variable("Q")
    result = solve_sat(Equivalent(p, q) & p)

    assert result.status == "satisfiable"
    assert result.assignment["P"] is True
    assert result.assignment["Q"] is True


def test_sat_detects_contradictory_equivalence():
    p = Variable("P")
    q = Variable("Q")
    result = solve_sat(Equivalent(p, q) & p & ~q)

    assert result.status == "unsatisfiable"


def test_sat_handles_nested_expressions():
    p = Variable("P")
    q = Variable("Q")
    r = Variable("R")

    expression = ((p | q) & (q.implies(r))) & p

    result = solve_sat(expression)

    assert result.status == "satisfiable"
    assert expression.evaluate(result.assignment)


def test_sat_returns_all_original_variables():
    p = Variable("P")
    q = Variable("Q")
    r = Variable("R")

    result = solve_sat(p | q | r)

    assert set(result.assignment) == {"P", "Q", "R"}
    assert (p | q | r).evaluate(result.assignment)


def test_sat_assignment_is_immutable():
    result = solve_sat(Variable("P"))

    with pytest.raises(TypeError):
        result.assignment["P"] = False


def test_sat_result_rejects_invalid_status():
    with pytest.raises(ValueError):
        SATResult("invalid", None, 0)


def test_sat_result_rejects_negative_node_count():
    with pytest.raises(ValueError):
        SATResult("unsatisfiable", None, -1)


def test_sat_result_rejects_boolean_node_count():
    with pytest.raises(TypeError):
        SATResult("unsatisfiable", None, True)


def test_sat_result_requires_assignment_for_satisfiable_status():
    with pytest.raises(ValueError):
        SATResult("satisfiable", None, 1)


def test_sat_result_rejects_assignment_for_unsatisfiable_status():
    with pytest.raises(ValueError):
        SATResult("unsatisfiable", {"P": True}, 1)


def test_sat_result_requires_limit_for_unknown_status():
    with pytest.raises(ValueError):
        SATResult("unknown", None, 1)


def test_sat_node_limit_returns_unknown():
    p = Variable("P")
    q = Variable("Q")

    result = solve_sat(p | q, max_nodes=1)

    assert result.status == "unknown"
    assert result.satisfiable is None
    assert result.assignment is None
    assert result.limit_reached


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "10"])
def test_sat_rejects_invalid_node_limits(limit):
    with pytest.raises(ValueError):
        solve_sat(Variable("P"), max_nodes=limit)


def test_sat_rejects_non_expression_input():
    with pytest.raises(TypeError):
        solve_sat("P")


@pytest.mark.parametrize(
    "expression",
    [
        Variable("P"),
        ~Variable("P"),
        Variable("P") & Variable("Q"),
        Variable("P") | Variable("Q"),
        Variable("P").implies(Variable("Q")),
        Variable("P").iff(Variable("Q")),
        (Variable("P") | Variable("Q")) & ~Variable("P"),
        (Variable("P") & Variable("Q")) | ~Variable("R"),
        (Variable("P").implies(Variable("Q")))
        & (Variable("Q").implies(Variable("R"))),
        Equivalent(
            Variable("P") & Variable("Q"),
            Variable("R") | ~Variable("P"),
        ),
        Constant(True),
        Constant(False),
    ],
)
def test_sat_agrees_with_truth_table_solver(expression):
    result = solve_sat(expression)

    assert result.status in {"satisfiable", "unsatisfiable"}
    assert result.satisfiable == is_satisfiable(expression)

    if result.satisfiable:
        assert expression.evaluate(result.assignment)
