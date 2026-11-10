import pytest

from core.algorithms.tree_search.interfaces import TreeSearchProblem
from core.algorithms.tree_search.minimax import MinimaxResult, minimax


def make_game():
    # Root (A) chooses left or right.
    # B then chooses between two terminal outcomes.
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

    def legal_actions(state):
        return transitions.get(state, {}).keys()

    def transition(state, action):
        return transitions[state][action]

    def terminal_test(state):
        return state in utilities

    def utility(state, player):
        value = utilities[state]
        return value if player == "A" else -value

    def current_player(state):
        return "A" if state == "root" else "B"

    return TreeSearchProblem(
        initial_state="root",
        players=("A", "B"),
        legal_actions=legal_actions,
        transition=transition,
        terminal_test=terminal_test,
        utility_function=utility,
        current_player=current_player,
    )


def test_minimax_returns_result_type():
    result = minimax(make_game())

    assert isinstance(result, MinimaxResult)


def test_minimax_selects_optimal_action():
    result = minimax(make_game())

    # B minimizes A's score:
    # left = min(-5, 3) = -5
    # right = min(-2, 2) = -2
    # A therefore chooses right.
    assert result.best_action == "right"
    assert result.value == -2


def test_minimax_counts_expanded_nodes():
    result = minimax(make_game())

    assert result.nodes_expanded == 3
    assert result.depth_reached == 2


def test_minimax_handles_terminal_root():
    problem = TreeSearchProblem(
        initial_state="finished",
        players=("A", "B"),
        legal_actions=lambda state: (),
        transition=lambda state, action: state,
        terminal_test=lambda state: True,
        utility_function=lambda state, player: 7 if player == "A" else -7,
        current_player=lambda state: "A",
    )

    result = minimax(problem)

    assert result.best_action is None
    assert result.value == 7
    assert result.nodes_expanded == 0
    assert result.depth_reached == 0


def test_minimax_supports_depth_limit():
    result = minimax(
        make_game(),
        depth_limit=1,
        evaluation_function=lambda state, player: {
            "left": 4,
            "right": 8,
        }[state],
    )

    assert result.best_action == "right"
    assert result.value == 8
    assert result.depth_reached == 1


def test_minimax_depth_zero_evaluates_root():
    result = minimax(
        make_game(),
        depth_limit=0,
        evaluation_function=lambda state, player: 12,
    )

    assert result.best_action is None
    assert result.value == 12
    assert result.nodes_expanded == 0
    assert result.depth_reached == 0


def test_minimax_requires_evaluation_for_depth_limit():
    with pytest.raises(ValueError, match="evaluation_function"):
        minimax(make_game(), depth_limit=2)


@pytest.mark.parametrize("depth", [-1, 1.5, True])
def test_minimax_rejects_invalid_depth_limit(depth):
    with pytest.raises((TypeError, ValueError)):
        minimax(
            make_game(),
            depth_limit=depth,
            evaluation_function=lambda state, player: 0,
        )


def test_minimax_rejects_non_callable_evaluation():
    with pytest.raises(TypeError, match="callable"):
        minimax(make_game(), evaluation_function="invalid")


@pytest.mark.parametrize("value", [True, "high", None])
def test_minimax_rejects_invalid_evaluation_values(value):
    with pytest.raises(TypeError, match="real numbers"):
        minimax(
            make_game(),
            depth_limit=1,
            evaluation_function=lambda state, player: value,
        )


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_minimax_rejects_non_finite_evaluation_values(value):
    with pytest.raises(ValueError, match="finite"):
        minimax(
            make_game(),
            depth_limit=1,
            evaluation_function=lambda state, player: value,
        )


def test_minimax_preserves_first_action_when_values_tie():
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

    result = minimax(problem)

    assert result.best_action == "first"
    assert result.value == 5


def test_minimax_supports_single_player_problem():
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

    result = minimax(problem)

    assert result.best_action == "high"
    assert result.value == 9
