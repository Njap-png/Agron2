import pytest

from core.algorithms.tree_search.interfaces import TreeSearchProblem
from core.algorithms.tree_search.minimax import MinimaxResult
from core.algorithms.tree_search.mcts import monte_carlo_tree_search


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


def make_single_player_game():
    transitions = {
        "root": {"bad": "bad", "good": "good"},
    }

    utilities = {"bad": -1, "good": 10}

    return TreeSearchProblem(
        initial_state="root",
        players=("A",),
        legal_actions=lambda state: transitions.get(state, {}).keys(),
        transition=lambda state, action: transitions[state][action],
        terminal_test=lambda state: state in utilities,
        utility_function=lambda state, player: utilities[state],
        current_player=lambda state: "A",
    )


def test_mcts_returns_result_type():
    result = monte_carlo_tree_search(make_game(), iterations=100, seed=7)

    assert isinstance(result, MinimaxResult)


def test_mcts_returns_legal_root_action():
    result = monte_carlo_tree_search(make_game(), iterations=100, seed=7)

    assert result.best_action in ("left", "right")


def test_mcts_selects_better_action_with_sufficient_iterations():
    result = monte_carlo_tree_search(
        make_game(),
        iterations=3000,
        seed=42,
    )

    assert result.best_action == "right"
    assert result.value == pytest.approx(-2.0, abs=0.01)


def test_mcts_supports_single_player_games():
    result = monte_carlo_tree_search(
        make_single_player_game(),
        iterations=200,
        seed=42,
    )

    assert result.best_action == "good"
    assert result.value == pytest.approx(10.0)


def test_mcts_is_reproducible_with_same_seed():
    first = monte_carlo_tree_search(make_game(), iterations=100, seed=123)
    second = monte_carlo_tree_search(make_game(), iterations=100, seed=123)

    assert first == second


def test_mcts_expands_root_actions():
    result = monte_carlo_tree_search(make_game(), iterations=100, seed=7)

    assert result.nodes_expanded >= 2
    assert result.nodes_visited >= 100


def test_mcts_records_search_depth():
    result = monte_carlo_tree_search(make_game(), iterations=100, seed=7)

    assert result.depth_reached >= 1


def test_mcts_handles_terminal_root():
    problem = TreeSearchProblem(
        initial_state="finished",
        players=("A", "B"),
        legal_actions=lambda state: (),
        transition=lambda state, action: state,
        terminal_test=lambda state: True,
        utility_function=lambda state, player: 7 if player == "A" else -7,
        current_player=lambda state: "A",
    )

    result = monte_carlo_tree_search(problem, iterations=10)

    assert result.best_action is None
    assert result.value == 7
    assert result.nodes_expanded == 0
    assert result.nodes_visited == 1
    assert result.depth_reached == 0


def test_mcts_supports_custom_rollout_policy():
    def policy(state, actions, rng):
        return actions[0]

    result = monte_carlo_tree_search(
        make_game(),
        iterations=100,
        rollout_policy=policy,
        seed=42,
    )

    assert result.best_action in ("left", "right")


def test_mcts_rejects_illegal_rollout_action():
    def policy(state, actions, rng):
        return "not_legal"

    with pytest.raises(ValueError, match="not legal"):
        monte_carlo_tree_search(
            make_game(),
            iterations=10,
            rollout_policy=policy,
            seed=42,
        )


@pytest.mark.parametrize("iterations", [0, -1])
def test_mcts_rejects_nonpositive_iterations(iterations):
    with pytest.raises(ValueError, match="positive"):
        monte_carlo_tree_search(make_game(), iterations=iterations)


@pytest.mark.parametrize("iterations", [True, 1.5, "10"])
def test_mcts_rejects_invalid_iteration_types(iterations):
    with pytest.raises(TypeError, match="integer"):
        monte_carlo_tree_search(make_game(), iterations=iterations)


@pytest.mark.parametrize("depth", [0, -1])
def test_mcts_rejects_nonpositive_rollout_depth(depth):
    with pytest.raises(ValueError, match="positive"):
        monte_carlo_tree_search(make_game(), max_rollout_depth=depth)


@pytest.mark.parametrize("depth", [True, 1.5, "10"])
def test_mcts_rejects_invalid_rollout_depth_types(depth):
    with pytest.raises(TypeError, match="integer"):
        monte_carlo_tree_search(make_game(), max_rollout_depth=depth)


@pytest.mark.parametrize("constant", [-1, float("inf"), float("nan")])
def test_mcts_rejects_invalid_exploration_constants(constant):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        monte_carlo_tree_search(make_game(), exploration_constant=constant)


@pytest.mark.parametrize("constant", [True, "1.4"])
def test_mcts_rejects_invalid_exploration_types(constant):
    with pytest.raises(TypeError, match="real number"):
        monte_carlo_tree_search(make_game(), exploration_constant=constant)


def test_mcts_rejects_non_callable_rollout_policy():
    with pytest.raises(TypeError, match="callable"):
        monte_carlo_tree_search(make_game(), rollout_policy="random")


@pytest.mark.parametrize("seed", [True, 1.5, "42"])
def test_mcts_rejects_invalid_seed(seed):
    with pytest.raises(TypeError, match="seed"):
        monte_carlo_tree_search(make_game(), seed=seed)


def test_mcts_supports_zero_exploration():
    result = monte_carlo_tree_search(
        make_game(),
        iterations=100,
        exploration_constant=0,
        seed=42,
    )

    assert result.best_action in ("left", "right")


def test_mcts_respects_rollout_depth_limit():
    result = monte_carlo_tree_search(
        make_game(),
        iterations=100,
        max_rollout_depth=1,
        seed=42,
    )

    assert result.best_action in ("left", "right")


def test_mcts_handles_a_root_with_one_legal_action():
    problem = TreeSearchProblem(
        initial_state="root",
        players=("A",),
        legal_actions=lambda state: ("only",) if state == "root" else (),
        transition=lambda state, action: "finished",
        terminal_test=lambda state: state == "finished",
        utility_function=lambda state, player: 5,
        current_player=lambda state: "A",
    )

    result = monte_carlo_tree_search(problem, iterations=20, seed=1)

    assert result.best_action == "only"
    assert result.value == pytest.approx(5.0)
