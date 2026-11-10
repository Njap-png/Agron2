import pytest

from core.algorithms.tree_search.alpha_beta import alpha_beta
from core.algorithms.tree_search.interfaces import TreeSearchProblem
from core.algorithms.tree_search.minimax import minimax


def make_game():
    transitions = {
        "root": {"left": "left", "right": "right"},
        "left": {"bad": "left_bad", "good": "left_good"},
        "right": {"bad": "right_bad", "good": "right_good"},
    }

    utilities = {
        "left_bad": -5,
        "left_good": 3,
        "right_bad": -2,
        "right_good": 2,
    }

    return TreeSearchProblem(
        initial_state="root",
        players=("A", "B"),
        legal_actions=lambda state: transitions.get(state, {}).keys(),
        transition=lambda state, action: transitions[state][action],
        terminal_test=lambda state: state in utilities,
        utility_function=lambda state, player: (
            utilities[state] if player == "A" else -utilities[state]
        ),
        current_player=lambda state: "A" if state == "root" else "B",
    )


def make_pruning_game():
    transitions = {
        "root": {
            "left": "left",
            "right": "right",
        },
        "left": {
            "left_a": "left_a",
            "left_b": "left_b",
        },
        "right": {
            "right_a": "right_a",
            "right_b": "right_b",
        },
    }

    utilities = {
        "left_a": 3,
        "left_b": 5,
        "right_a": 2,
        "right_b": 9,
    }

    return TreeSearchProblem(
        initial_state="root",
        players=("A", "B"),
        legal_actions=lambda state: transitions.get(state, {}).keys(),
        transition=lambda state, action: transitions[state][action],
        terminal_test=lambda state: state in utilities,
        utility_function=lambda state, player: (
            utilities[state] if player == "A" else -utilities[state]
        ),
        current_player=lambda state: "A" if state == "root" else "B",
    )


def test_alpha_beta_returns_same_result_as_minimax():
    problem = make_game()

    expected = minimax(problem)
    actual = alpha_beta(problem)

    assert actual.best_action == expected.best_action
    assert actual.value == expected.value


def test_alpha_beta_prunes_unnecessary_branches():
    problem = make_pruning_game()

    minimax_result = minimax(problem)
    alpha_beta_result = alpha_beta(problem)

    assert alpha_beta_result.best_action == minimax_result.best_action
    assert alpha_beta_result.value == minimax_result.value
    assert alpha_beta_result.nodes_visited < minimax_result.nodes_visited


def test_alpha_beta_handles_terminal_root():
    problem = TreeSearchProblem(
        initial_state="finished",
        players=("A", "B"),
        legal_actions=lambda state: (),
        transition=lambda state, action: state,
        terminal_test=lambda state: True,
        utility_function=lambda state, player: 7 if player == "A" else -7,
        current_player=lambda state: "A",
    )

    result = alpha_beta(problem)

    assert result.best_action is None
    assert result.value == 7
    assert result.nodes_expanded == 0


def test_alpha_beta_supports_depth_limit():
    problem = make_game()

    result = alpha_beta(
        problem,
        depth_limit=1,
        evaluation_function=lambda state, player: {
            "left": 4,
            "right": 8,
        }[state],
    )

    assert result.best_action == "right"
    assert result.value == 8
    assert result.depth_reached == 1


def test_alpha_beta_depth_zero():
    result = alpha_beta(
        make_game(),
        depth_limit=0,
        evaluation_function=lambda state, player: 12,
    )

    assert result.best_action is None
    assert result.value == 12
    assert result.nodes_expanded == 0


def test_alpha_beta_requires_evaluation_function():
    with pytest.raises(ValueError, match="evaluation_function"):
        alpha_beta(make_game(), depth_limit=2)


@pytest.mark.parametrize("depth", [-1, 1.5, True])
def test_alpha_beta_rejects_invalid_depth(depth):
    with pytest.raises((TypeError, ValueError)):
        alpha_beta(
            make_game(),
            depth_limit=depth,
            evaluation_function=lambda state, player: 0,
        )


def test_alpha_beta_rejects_invalid_evaluation_function():
    with pytest.raises(TypeError, match="callable"):
        alpha_beta(make_game(), evaluation_function="invalid")


@pytest.mark.parametrize("value", [True, "invalid", None])
def test_alpha_beta_rejects_invalid_evaluation_values(value):
    with pytest.raises(TypeError, match="real numbers"):
        alpha_beta(
            make_game(),
            depth_limit=1,
            evaluation_function=lambda state, player: value,
        )


@pytest.mark.parametrize(
    "value",
    [float("inf"), float("-inf"), float("nan")],
)
def test_alpha_beta_rejects_non_finite_evaluation_values(value):
    with pytest.raises(ValueError, match="finite"):
        alpha_beta(
            make_game(),
            depth_limit=1,
            evaluation_function=lambda state, player: value,
        )


def test_alpha_beta_supports_single_player_problem():
    transitions = {"root": {"low": "low", "high": "high"}}
    utilities = {"low": 2, "high": 9}

    problem = TreeSearchProblem(
        initial_state="root",
        players=("A",),
        legal_actions=lambda state: transitions.get(state, {}).keys(),
        transition=lambda state, action: transitions[state][action],
        terminal_test=lambda state: state in utilities,
        utility_function=lambda state, player: utilities[state],
        current_player=lambda state: "A",
    )

    result = alpha_beta(problem)

    assert result.best_action == "high"
    assert result.value == 9


def test_alpha_beta_preserves_first_action_on_ties():
    transitions = {"root": {"first": "one", "second": "two"}}

    problem = TreeSearchProblem(
        initial_state="root",
        players=("A",),
        legal_actions=lambda state: transitions.get(state, {}).keys(),
        transition=lambda state, action: transitions[state][action],
        terminal_test=lambda state: state in {"one", "two"},
        utility_function=lambda state, player: 5,
        current_player=lambda state: "A",
    )

    result = alpha_beta(problem)

    assert result.best_action == "first"
    assert result.value == 5
