import math

import pytest

from core.algorithms.search.interfaces import SearchProblem, SearchResult


def make_problem():
    graph = {
        "A": [("B", 1), ("C", 2)],
        "B": [("D", 3)],
        "C": [("D", 1)],
        "D": [],
    }

    return SearchProblem(
        initial_state="A",
        goal_test=lambda state: state == "D",
        successor_function=lambda state: graph[state],
    )


def test_search_problem_accepts_valid_configuration():
    problem = make_problem()

    assert problem.initial_state == "A"
    assert problem.is_goal("D")
    assert not problem.is_goal("A")


def test_search_problem_returns_validated_successors():
    problem = make_problem()

    assert problem.successors("A") == [("B", 1.0), ("C", 2.0)]


def test_search_problem_accepts_integer_and_float_costs():
    problem = SearchProblem(
        initial_state=0,
        goal_test=lambda state: state == 2,
        successor_function=lambda state: [(state + 1, 1)]
        if state < 2 else [],
    )

    assert problem.successors(0) == [(1, 1.0)]


def test_search_problem_rejects_unhashable_initial_state():
    with pytest.raises(TypeError, match="hashable"):
        SearchProblem([], lambda state: False, lambda state: [])


def test_search_problem_rejects_non_callable_goal_test():
    with pytest.raises(TypeError, match="goal_test"):
        SearchProblem("A", None, lambda state: [])


def test_search_problem_rejects_non_callable_successor_function():
    with pytest.raises(TypeError, match="successor_function"):
        SearchProblem("A", lambda state: False, None)


def test_goal_test_must_return_boolean():
    problem = SearchProblem("A", lambda state: 1, lambda state: [])

    with pytest.raises(TypeError, match="boolean"):
        problem.is_goal("A")


def test_successor_function_must_return_iterable():
    problem = SearchProblem("A", lambda state: False, lambda state: None)

    with pytest.raises(TypeError, match="iterable"):
        problem.successors("A")


def test_successor_entries_must_be_state_cost_pairs():
    problem = SearchProblem("A", lambda state: False, lambda state: ["B"])

    with pytest.raises(ValueError, match="state.*cost"):
        problem.successors("A")


@pytest.mark.parametrize("cost", [-1, float("inf"), float("-inf"), float("nan")])
def test_transition_cost_must_be_finite_and_non_negative(cost):
    problem = SearchProblem(
        "A",
        lambda state: False,
        lambda state: [("B", cost)],
    )

    with pytest.raises(ValueError, match="finite and non-negative"):
        problem.successors("A")


@pytest.mark.parametrize("cost", [True, False, "1", None])
def test_transition_cost_must_be_real_number(cost):
    problem = SearchProblem(
        "A",
        lambda state: False,
        lambda state: [("B", cost)],
    )

    with pytest.raises(TypeError, match="real numbers"):
        problem.successors("A")


def test_successful_search_result():
    result = SearchResult(
        found=True,
        path=("A", "B", "D"),
        cost=4.0,
        expanded_nodes=3,
        generated_nodes=4,
        algorithm="test",
    )

    assert result.found
    assert result.path == ("A", "B", "D")
    assert result.cost == 4.0


def test_unsuccessful_search_result_uses_infinite_cost():
    result = SearchResult(
        found=False,
        path=None,
        cost=math.inf,
        expanded_nodes=2,
        generated_nodes=2,
        algorithm="test",
    )

    assert not result.found
    assert result.path is None
    assert math.isinf(result.cost)


def test_successful_result_requires_non_empty_tuple_path():
    with pytest.raises(ValueError, match="non-empty path"):
        SearchResult(True, None, 1.0, 1, 1, "test")


def test_unsuccessful_result_requires_none_path():
    with pytest.raises(ValueError, match="path=None"):
        SearchResult(False, ("A",), math.inf, 1, 1, "test")


@pytest.mark.parametrize("cost", [-1, math.inf, math.nan])
def test_successful_result_rejects_invalid_cost(cost):
    with pytest.raises(ValueError, match="finite and non-negative"):
        SearchResult(True, ("A",), cost, 1, 1, "test")


@pytest.mark.parametrize("cost", [0, 1.0, math.nan, -math.inf])
def test_unsuccessful_result_requires_positive_infinity(cost):
    with pytest.raises(ValueError, match="cost=math.inf"):
        SearchResult(False, None, cost, 1, 1, "test")


@pytest.mark.parametrize("cost", [True, "1", None])
def test_result_cost_must_be_numeric(cost):
    with pytest.raises(TypeError, match="real number"):
        SearchResult(True, ("A",), cost, 1, 1, "test")


@pytest.mark.parametrize("counter", [-1, 1.5, True])
def test_result_rejects_invalid_node_counters(counter):
    with pytest.raises((TypeError, ValueError)):
        SearchResult(True, ("A",), 0.0, counter, 1, "test")


def test_result_rejects_unhashable_path_state():
    with pytest.raises(TypeError, match="hashable"):
        SearchResult(True, ([],), 0.0, 1, 1, "test")


def test_result_requires_non_empty_algorithm_name():
    with pytest.raises(ValueError, match="algorithm"):
        SearchResult(True, ("A",), 0.0, 1, 1, "  ")
