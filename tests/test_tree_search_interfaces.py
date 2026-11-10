import pytest

from core.algorithms.tree_search.interfaces import TreeSearchProblem


def make_problem():
    transitions = {
        "start": {"left": "left", "right": "right"},
        "left": {"finish": "win"},
        "right": {"finish": "loss"},
    }

    terminal_states = {"win", "loss"}

    def legal_actions(state):
        return transitions.get(state, {}).keys()

    def transition(state, action):
        return transitions[state][action]

    def terminal_test(state):
        return state in terminal_states

    def utility(state, player):
        if state == "win":
            return 1 if player == "A" else -1
        if state == "loss":
            return -1 if player == "A" else 1
        return 0

    def current_player(state):
        return "A" if state == "start" else "B"

    return TreeSearchProblem(
        initial_state="start",
        players=("A", "B"),
        legal_actions=legal_actions,
        transition=transition,
        terminal_test=terminal_test,
        utility_function=utility,
        current_player=current_player,
    )


def test_problem_initialization():
    problem = make_problem()

    assert problem.initial_state == "start"
    assert problem.players == ("A", "B")


def test_problem_rejects_invalid_player_count():
    with pytest.raises(ValueError, match="one or two"):
        TreeSearchProblem(
            initial_state="start",
            players=(),
            legal_actions=lambda state: [],
            transition=lambda state, action: state,
            terminal_test=lambda state: True,
            utility_function=lambda state, player: 0,
            current_player=lambda state: "A",
        )


def test_problem_rejects_duplicate_players():
    with pytest.raises(ValueError, match="distinct"):
        TreeSearchProblem(
            initial_state="start",
            players=("A", "A"),
            legal_actions=lambda state: ["move"],
            transition=lambda state, action: state,
            terminal_test=lambda state: False,
            utility_function=lambda state, player: 0,
            current_player=lambda state: "A",
        )


def test_problem_rejects_unhashable_initial_state():
    with pytest.raises(TypeError, match="hashable"):
        TreeSearchProblem(
            initial_state=[],
            players=("A",),
            legal_actions=lambda state: ["move"],
            transition=lambda state, action: state,
            terminal_test=lambda state: False,
            utility_function=lambda state, player: 0,
            current_player=lambda state: "A",
        )


def test_problem_rejects_non_callable_functions():
    with pytest.raises(TypeError, match="legal_actions"):
        TreeSearchProblem(
            initial_state="start",
            players=("A",),
            legal_actions=None,
            transition=lambda state, action: state,
            terminal_test=lambda state: False,
            utility_function=lambda state, player: 0,
            current_player=lambda state: "A",
        )


def test_terminal_detection():
    problem = make_problem()

    assert not problem.is_terminal("start")
    assert problem.is_terminal("win")
    assert problem.is_terminal("loss")


def test_actions_return_legal_actions():
    problem = make_problem()

    assert set(problem.actions("start")) == {"left", "right"}


def test_terminal_state_has_no_actions():
    problem = make_problem()

    assert problem.actions("win") == ()


def test_nonterminal_state_requires_legal_actions():
    problem = make_problem()

    with pytest.raises(ValueError, match="at least one"):
        problem.actions("unknown")


def test_actions_reject_duplicates():
    problem = TreeSearchProblem(
        initial_state="start",
        players=("A",),
        legal_actions=lambda state: ["move", "move"],
        transition=lambda state, action: "finish",
        terminal_test=lambda state: False,
        utility_function=lambda state, player: 0,
        current_player=lambda state: "A",
    )

    with pytest.raises(ValueError, match="duplicates"):
        problem.actions("start")


def test_actions_reject_unhashable_action():
    problem = TreeSearchProblem(
        initial_state="start",
        players=("A",),
        legal_actions=lambda state: [["move"]],
        transition=lambda state, action: "finish",
        terminal_test=lambda state: False,
        utility_function=lambda state, player: 0,
        current_player=lambda state: "A",
    )

    with pytest.raises(TypeError, match="hashable"):
        problem.actions("start")


def test_apply_legal_action():
    problem = make_problem()

    assert problem.apply_action("start", "left") == "left"


def test_apply_illegal_action():
    problem = make_problem()

    with pytest.raises(ValueError, match="not legal"):
        problem.apply_action("start", "invalid")


def test_transition_result_must_be_hashable():
    problem = TreeSearchProblem(
        initial_state="start",
        players=("A",),
        legal_actions=lambda state: ["move"],
        transition=lambda state, action: [],
        terminal_test=lambda state: False,
        utility_function=lambda state, player: 0,
        current_player=lambda state: "A",
    )

    with pytest.raises(TypeError, match="hashable"):
        problem.apply_action("start", "move")


def test_player_to_move():
    problem = make_problem()

    assert problem.player_to_move("start") == "A"
    assert problem.player_to_move("left") == "B"


def test_player_to_move_rejects_unknown_player():
    problem = TreeSearchProblem(
        initial_state="start",
        players=("A",),
        legal_actions=lambda state: ["move"],
        transition=lambda state, action: state,
        terminal_test=lambda state: False,
        utility_function=lambda state, player: 0,
        current_player=lambda state: "B",
    )

    with pytest.raises(ValueError, match="not defined"):
        problem.player_to_move("start")


def test_utility_values():
    problem = make_problem()

    assert problem.utility("win", "A") == 1.0
    assert problem.utility("win", "B") == -1.0
    assert problem.utility("loss", "A") == -1.0
    assert problem.utility("loss", "B") == 1.0


def test_utility_rejects_unknown_player():
    problem = make_problem()

    with pytest.raises(ValueError, match="not defined"):
        problem.utility("win", "C")


@pytest.mark.parametrize("value", [True, "1", None])
def test_utility_rejects_non_numeric_values(value):
    problem = TreeSearchProblem(
        initial_state="start",
        players=("A",),
        legal_actions=lambda state: ["move"],
        transition=lambda state, action: "finish",
        terminal_test=lambda state: False,
        utility_function=lambda state, player: value,
        current_player=lambda state: "A",
    )

    with pytest.raises(TypeError, match="real numbers"):
        problem.utility("start", "A")


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_utility_rejects_non_finite_values(value):
    problem = TreeSearchProblem(
        initial_state="start",
        players=("A",),
        legal_actions=lambda state: ["move"],
        transition=lambda state, action: "finish",
        terminal_test=lambda state: False,
        utility_function=lambda state, player: value,
        current_player=lambda state: "A",
    )

    with pytest.raises(ValueError, match="finite"):
        problem.utility("start", "A")


def test_terminal_test_must_return_boolean():
    problem = TreeSearchProblem(
        initial_state="start",
        players=("A",),
        legal_actions=lambda state: ["move"],
        transition=lambda state, action: state,
        terminal_test=lambda state: 1,
        utility_function=lambda state, player: 0,
        current_player=lambda state: "A",
    )

    with pytest.raises(TypeError, match="boolean"):
        problem.is_terminal("start")


def test_actions_must_return_iterable():
    problem = TreeSearchProblem(
        initial_state="start",
        players=("A",),
        legal_actions=lambda state: None,
        transition=lambda state, action: state,
        terminal_test=lambda state: False,
        utility_function=lambda state, player: 0,
        current_player=lambda state: "A",
    )

    with pytest.raises(TypeError, match="iterable"):
        problem.actions("start")


def test_single_player_problem():
    problem = TreeSearchProblem(
        initial_state="start",
        players=("agent",),
        legal_actions=lambda state: ["finish"],
        transition=lambda state, action: "done",
        terminal_test=lambda state: state == "done",
        utility_function=lambda state, player: 10,
        current_player=lambda state: "agent",
    )

    assert problem.player_to_move("start") == "agent"
    assert problem.utility("done", "agent") == 10.0
