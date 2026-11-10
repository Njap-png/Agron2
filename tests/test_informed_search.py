import math

import pytest

from core.algorithms.search.interfaces import SearchProblem
from core.algorithms.search.informed import (
    a_star_search,
    greedy_best_first_search,
)


def make_problem(graph, initial="A", goal="G"):
    return SearchProblem(
        initial_state=initial,
        goal_test=lambda state: state == goal,
        successor_function=lambda state: graph.get(state, []),
    )


def test_greedy_best_first_search_finds_goal():
    graph = {
        "A": [("B", 1), ("C", 1)],
        "B": [("G", 1)],
        "C": [("G", 5)],
    }

    heuristic = {"A": 2, "B": 1, "C": 4, "G": 0}

    result = greedy_best_first_search(
        make_problem(graph),
        heuristic.__getitem__,
    )

    assert result.found
    assert result.path == ("A", "B", "G")
    assert result.cost == 2.0
    assert result.algorithm == "greedy_best_first_search"


def test_greedy_best_first_search_is_not_guaranteed_optimal():
    graph = {
        "A": [("B", 1), ("C", 2)],
        "B": [("G", 100)],
        "C": [("G", 2)],
    }

    heuristic = {"A": 0, "B": 0, "C": 5, "G": 0}

    result = greedy_best_first_search(
        make_problem(graph),
        heuristic.__getitem__,
    )

    assert result.found
    assert result.path == ("A", "B", "G")
    assert result.cost == 101.0


def test_a_star_finds_least_cost_path():
    graph = {
        "A": [("B", 2), ("C", 5)],
        "B": [("C", 1), ("G", 8)],
        "C": [("G", 2)],
    }

    heuristic = {"A": 3, "B": 2, "C": 1, "G": 0}

    result = a_star_search(
        make_problem(graph),
        heuristic.__getitem__,
    )

    assert result.found
    assert result.path == ("A", "B", "C", "G")
    assert result.cost == 5.0
    assert result.algorithm == "a_star_search"


def test_a_star_reopens_state_after_cheaper_path_is_found():
    graph = {
        "S": [("A", 3), ("B", 1)],
        "A": [("C", 1)],
        "B": [("A", 1)],
        "C": [("G", 2)],
    }

    # Admissible but inconsistent heuristic.
    heuristic = {
        "S": 4,
        "A": 2,
        "B": 3,
        "C": 0,
        "G": 0,
    }

    result = a_star_search(
        make_problem(graph, initial="S"),
        heuristic.__getitem__,
    )

    assert result.found
    assert result.path == ("S", "B", "A", "C", "G")
    assert result.cost == 5.0


def test_a_star_with_zero_heuristic_matches_uniform_cost():
    graph = {
        "A": [("B", 5), ("C", 1)],
        "C": [("B", 1)],
        "B": [("G", 2)],
    }

    problem = make_problem(graph)

    result = a_star_search(problem, lambda state: 0)

    assert result.found
    assert result.cost == 4.0
    assert result.path == ("A", "C", "B", "G")


def test_informed_search_handles_initial_goal():
    problem = make_problem({}, initial="A", goal="A")

    for algorithm in (greedy_best_first_search, a_star_search):
        result = algorithm(problem, lambda state: 0)

        assert result.found
        assert result.path == ("A",)
        assert result.cost == 0.0


@pytest.mark.parametrize(
    "algorithm",
    [greedy_best_first_search, a_star_search],
)
def test_informed_search_handles_unreachable_goal(algorithm):
    graph = {"A": [("B", 1)], "B": []}

    result = algorithm(
        make_problem(graph),
        lambda state: 0,
    )

    assert not result.found
    assert result.path is None
    assert math.isinf(result.cost)


@pytest.mark.parametrize(
    "algorithm",
    [greedy_best_first_search, a_star_search],
)
def test_informed_search_rejects_non_callable_heuristic(algorithm):
    with pytest.raises(TypeError, match="callable"):
        algorithm(make_problem({}), None)


@pytest.mark.parametrize(
    "value",
    [True, "1", None],
)
def test_heuristic_must_return_real_number(value):
    problem = make_problem({"A": []})

    with pytest.raises(TypeError, match="real numbers"):
        a_star_search(problem, lambda state: value)


@pytest.mark.parametrize(
    "value",
    [-1, math.inf, -math.inf, math.nan],
)
def test_heuristic_must_be_finite_and_non_negative(value):
    problem = make_problem({"A": []})

    with pytest.raises(ValueError, match="finite and non-negative"):
        greedy_best_first_search(problem, lambda state: value)


def test_informed_search_handles_cycles():
    graph = {
        "A": [("B", 1)],
        "B": [("A", 1), ("G", 2)],
    }

    for algorithm in (greedy_best_first_search, a_star_search):
        result = algorithm(
            make_problem(graph),
            lambda state: 0,
        )

        assert result.found
        assert result.path == ("A", "B", "G")
        assert result.cost == 3.0
