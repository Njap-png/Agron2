import math

import pytest

from core.algorithms.search.interfaces import SearchProblem
from core.algorithms.search.bidirectional import bidirectional_search


def make_graph(graph, initial="A", goal="G"):
    reverse = {}

    for state, edges in graph.items():
        reverse.setdefault(state, [])

        for next_state, cost in edges:
            reverse.setdefault(next_state, [])
            reverse[next_state].append((state, cost))

    problem = SearchProblem(
        initial_state=initial,
        goal_test=lambda state: state == goal,
        successor_function=lambda state: graph.get(state, []),
    )

    reverse_successors = lambda state: reverse.get(state, [])

    return problem, reverse_successors


def test_bidirectional_search_finds_weighted_shortest_path():
    graph = {
        "A": [("B", 10), ("C", 2)],
        "B": [("G", 2)],
        "C": [("B", 1), ("G", 10)],
        "G": [],
    }

    problem, reverse = make_graph(graph)

    result = bidirectional_search(problem, "G", reverse)

    assert result.found
    assert result.path == ("A", "C", "B", "G")
    assert result.cost == 5.0
    assert result.algorithm == "bidirectional_search"


def test_bidirectional_search_handles_directed_graph():
    graph = {
        "A": [("B", 1)],
        "B": [("C", 2)],
        "C": [("G", 3)],
        "G": [],
    }

    problem, reverse = make_graph(graph)

    result = bidirectional_search(problem, "G", reverse)

    assert result.found
    assert result.path == ("A", "B", "C", "G")
    assert result.cost == 6.0


def test_bidirectional_search_does_not_use_nonexistent_reverse_edges():
    graph = {
        "A": [("B", 1)],
        "B": [],
        "G": [],
    }

    problem, reverse = make_graph(graph)

    result = bidirectional_search(problem, "G", reverse)

    assert not result.found
    assert result.path is None
    assert math.isinf(result.cost)


def test_bidirectional_search_handles_initial_state_as_goal():
    problem, reverse = make_graph({}, initial="A", goal="A")

    result = bidirectional_search(problem, "A", reverse)

    assert result.found
    assert result.path == ("A",)
    assert result.cost == 0.0
    assert result.expanded_nodes == 0


def test_bidirectional_search_handles_zero_cost_edges():
    graph = {
        "A": [("B", 0)],
        "B": [("G", 0)],
        "G": [],
    }

    problem, reverse = make_graph(graph)

    result = bidirectional_search(problem, "G", reverse)

    assert result.found
    assert result.path == ("A", "B", "G")
    assert result.cost == 0.0


def test_bidirectional_search_handles_cycles():
    graph = {
        "A": [("B", 1)],
        "B": [("A", 1), ("C", 1)],
        "C": [("B", 1), ("G", 1)],
        "G": [],
    }

    problem, reverse = make_graph(graph)

    result = bidirectional_search(problem, "G", reverse)

    assert result.found
    assert result.path == ("A", "B", "C", "G")
    assert result.cost == 3.0


def test_bidirectional_search_rejects_non_goal_target():
    problem, reverse = make_graph(
        {"A": [("B", 1)], "B": []}
    )

    with pytest.raises(ValueError, match="goal_test"):
        bidirectional_search(problem, "B", reverse)


def test_bidirectional_search_rejects_non_callable_reverse_function():
    problem, _ = make_graph({"A": [("G", 1)], "G": []})

    with pytest.raises(TypeError, match="callable"):
        bidirectional_search(problem, "G", None)


def test_bidirectional_search_rejects_invalid_reverse_cost():
    graph = {
        "A": [("B", 1)],
        "B": [("G", 1)],
        "G": [],
    }
    problem = SearchProblem(
        initial_state="A",
        goal_test=lambda state: state == "G",
        successor_function=lambda state: graph.get(state, []),
    )

    def invalid_reverse(state):
        if state == "G":
            return [("B", -1)]
        return []

    with pytest.raises(ValueError, match="finite and non-negative"):
        bidirectional_search(problem, "G", invalid_reverse)


def test_bidirectional_search_reports_node_counts():
    graph = {
        "A": [("B", 1)],
        "B": [("G", 1)],
        "G": [],
    }

    problem, reverse = make_graph(graph)

    result = bidirectional_search(problem, "G", reverse)

    assert result.found
    assert result.expanded_nodes > 0
    assert result.generated_nodes >= 2
