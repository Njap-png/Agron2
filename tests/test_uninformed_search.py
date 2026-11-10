import math

import pytest

from core.algorithms.search.interfaces import SearchProblem
from core.algorithms.search.uninformed import (
    breadth_first_search,
    depth_first_search,
    iterative_deepening_search,
    uniform_cost_search,
)


def make_problem(graph, initial="A", goal="G"):
    return SearchProblem(
        initial_state=initial,
        goal_test=lambda state: state == goal,
        successor_function=lambda state: graph.get(state, []),
    )


def test_breadth_first_search_finds_shallowest_path():
    graph = {
        "A": [("B", 1), ("C", 1)],
        "B": [("D", 1)],
        "D": [("G", 1)],
        "C": [("G", 10)],
    }

    result = breadth_first_search(make_problem(graph))

    assert result.found
    assert result.path == ("A", "C", "G")
    assert result.cost == 11.0
    assert result.algorithm == "breadth_first_search"


def test_breadth_first_search_does_not_claim_weighted_optimality():
    graph = {
        "A": [("G", 20), ("B", 1)],
        "B": [("G", 1)],
    }

    result = breadth_first_search(make_problem(graph))

    assert result.found
    assert result.path == ("A", "G")
    assert result.cost == 20.0


def test_depth_first_search_finds_goal():
    graph = {
        "A": [("B", 1), ("C", 1)],
        "B": [("D", 1)],
        "D": [("G", 1)],
        "C": [("G", 2)],
    }

    result = depth_first_search(make_problem(graph))

    assert result.found
    assert result.path[0] == "A"
    assert result.path[-1] == "G"
    assert result.algorithm == "depth_first_search"


def test_depth_first_search_respects_depth_limit():
    graph = {
        "A": [("B", 1)],
        "B": [("G", 1)],
    }

    result = depth_first_search(make_problem(graph), max_depth=1)

    assert not result.found
    assert result.path is None
    assert math.isinf(result.cost)


def test_depth_first_search_accepts_goal_at_depth_limit():
    graph = {"A": [("G", 2)]}

    result = depth_first_search(make_problem(graph), max_depth=1)

    assert result.found
    assert result.path == ("A", "G")


def test_depth_first_search_rejects_invalid_depth_limit():
    graph = {"A": []}
    problem = make_problem(graph)

    with pytest.raises(ValueError):
        depth_first_search(problem, max_depth=-1)

    with pytest.raises(TypeError):
        depth_first_search(problem, max_depth=1.5)


def test_uniform_cost_search_finds_least_cost_path():
    graph = {
        "A": [("G", 20), ("B", 2), ("C", 5)],
        "B": [("G", 3)],
        "C": [("G", 1)],
    }

    result = uniform_cost_search(make_problem(graph))

    assert result.found
    assert result.path == ("A", "B", "G")
    assert result.cost == 5.0
    assert result.algorithm == "uniform_cost_search"


def test_uniform_cost_search_updates_expensive_route():
    graph = {
        "A": [("B", 10), ("C", 1)],
        "C": [("B", 1)],
        "B": [("G", 1)],
    }

    result = uniform_cost_search(make_problem(graph))

    assert result.found
    assert result.path == ("A", "C", "B", "G")
    assert result.cost == 3.0


def test_uniform_cost_search_handles_zero_cost_edges():
    graph = {
        "A": [("B", 0)],
        "B": [("G", 0)],
    }

    result = uniform_cost_search(make_problem(graph))

    assert result.found
    assert result.cost == 0.0


def test_iterative_deepening_finds_shallowest_goal():
    graph = {
        "A": [("B", 1), ("C", 1)],
        "B": [("D", 1)],
        "D": [("G", 1)],
        "C": [("G", 1)],
    }

    result = iterative_deepening_search(make_problem(graph))

    assert result.found
    assert result.path == ("A", "C", "G")
    assert result.algorithm == "iterative_deepening_search"


def test_iterative_deepening_respects_max_depth():
    graph = {
        "A": [("B", 1)],
        "B": [("G", 1)],
    }

    result = iterative_deepening_search(
        make_problem(graph),
        max_depth=1,
    )

    assert not result.found
    assert result.path is None


def test_iterative_deepening_accepts_goal_at_max_depth():
    graph = {"A": [("G", 1)]}

    result = iterative_deepening_search(
        make_problem(graph),
        max_depth=1,
    )

    assert result.found
    assert result.path == ("A", "G")


@pytest.mark.parametrize(
    "algorithm",
    [
        breadth_first_search,
        depth_first_search,
        uniform_cost_search,
        iterative_deepening_search,
    ],
)
def test_search_algorithms_handle_unreachable_goal(algorithm):
    graph = {
        "A": [("B", 1)],
        "B": [("A", 1)],
        "C": [],
    }

    result = algorithm(make_problem(graph))

    assert not result.found
    assert result.path is None
    assert math.isinf(result.cost)
    assert result.expanded_nodes >= 0
    assert result.generated_nodes >= 1


@pytest.mark.parametrize(
    "algorithm",
    [
        breadth_first_search,
        depth_first_search,
        uniform_cost_search,
        iterative_deepening_search,
    ],
)
def test_search_algorithms_handle_initial_state_as_goal(algorithm):
    problem = make_problem({}, initial="A", goal="A")

    result = algorithm(problem)

    assert result.found
    assert result.path == ("A",)
    assert result.cost == 0.0
    assert result.expanded_nodes == 0
    assert result.generated_nodes == 1


def test_search_algorithms_handle_cycles():
    graph = {
        "A": [("B", 1)],
        "B": [("C", 1), ("A", 1)],
        "C": [("B", 1), ("G", 1)],
    }

    for algorithm in (
        breadth_first_search,
        depth_first_search,
        uniform_cost_search,
        iterative_deepening_search,
    ):
        result = algorithm(make_problem(graph))
        assert result.found
        assert result.path[0] == "A"
        assert result.path[-1] == "G"


def test_iterative_deepening_rejects_invalid_depth_limit():
    problem = make_problem({"A": []})

    with pytest.raises(ValueError):
        iterative_deepening_search(problem, max_depth=-1)

    with pytest.raises(TypeError):
        iterative_deepening_search(problem, max_depth=True)
