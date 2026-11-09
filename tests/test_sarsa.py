import pytest

from core.learning.reinforcement.sarsa import SARSA


def test_sarsa_can_be_created():
    learner = SARSA()
    assert learner is not None


def test_q_values_start_at_zero():
    learner = SARSA()
    assert learner.get_q_value("A", "left") == 0.0


def test_sarsa_stores_updated_values():
    learner = SARSA(learning_rate=1.0, discount_factor=0.0)

    learner.update("A", "left", 5.0, "B", "right")

    assert learner.get_q_value("A", "left") == 5.0


def test_sarsa_uses_learning_rate():
    learner = SARSA(learning_rate=0.5, discount_factor=0.0)

    learner.update("A", "left", 10.0, "B", "right")

    assert learner.get_q_value("A", "left") == 5.0


def test_sarsa_uses_actual_next_action():
    learner = SARSA(learning_rate=1.0, discount_factor=0.9)

    learner.update("B", "left", 0.0, "C", "left")
    learner.update("B", "right", 10.0, "C", "left")
    learner.update("A", "left", 2.0, "B", "left")

    assert learner.get_q_value("A", "left") == pytest.approx(2.0)


def test_sarsa_terminal_state_does_not_bootstrap():
    learner = SARSA(learning_rate=1.0, discount_factor=0.9)

    learner.update("B", "left", 100.0, "C", "right")
    learner.update(
        "A", "left", 5.0, "B", None, terminated=True
    )

    assert learner.get_q_value("A", "left") == 5.0


def test_sarsa_non_terminal_state_bootstraps():
    learner = SARSA(learning_rate=1.0, discount_factor=0.5)

    learner.update("B", "left", 10.0, "C", "right")
    learner.update("A", "left", 2.0, "B", "left")

    assert learner.get_q_value("A", "left") == 7.0


def test_epsilon_zero_selects_best_action():
    learner = SARSA(epsilon=0.0)

    learner.update("A", "right", 10.0, "B", "left")

    assert learner.choose_action("A", ["left", "right"]) == "right"


def test_epsilon_one_selects_an_available_action():
    learner = SARSA(epsilon=1.0, seed=42)

    action = learner.choose_action("A", ["left", "right"])

    assert action in ["left", "right"]


def test_action_selection_rejects_empty_actions():
    learner = SARSA()

    with pytest.raises(ValueError):
        learner.choose_action("A", [])


def test_action_selection_rejects_duplicate_actions():
    learner = SARSA()

    with pytest.raises(ValueError):
        learner.choose_action("A", ["left", "left"])


def test_action_selection_is_reproducible():
    first = SARSA(epsilon=1.0, seed=42)
    second = SARSA(epsilon=1.0, seed=42)

    actions = ["left", "right", "up", "down"]

    first_results = [
        first.choose_action("A", actions) for _ in range(20)
    ]
    second_results = [
        second.choose_action("A", actions) for _ in range(20)
    ]

    assert first_results == second_results


def test_learning_rate_must_be_between_zero_and_one():
    for value in [-0.1, 1.1]:
        with pytest.raises(ValueError):
            SARSA(learning_rate=value)


def test_discount_factor_must_be_between_zero_and_one():
    for value in [-0.1, 1.1]:
        with pytest.raises(ValueError):
            SARSA(discount_factor=value)


def test_epsilon_must_be_between_zero_and_one():
    for value in [-0.1, 1.1]:
        with pytest.raises(ValueError):
            SARSA(epsilon=value)


def test_learning_rate_rejects_boolean():
    with pytest.raises(TypeError):
        SARSA(learning_rate=True)


def test_sarsa_rejects_non_finite_parameters():
    for value in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError):
            SARSA(learning_rate=value)


def test_update_rejects_non_finite_reward():
    learner = SARSA()

    with pytest.raises(ValueError):
        learner.update("A", "left", float("nan"), "B", "right")


def test_epsilon_decay_reduces_exploration():
    learner = SARSA(
        epsilon=1.0,
        epsilon_decay=0.5,
        min_epsilon=0.1,
    )

    learner.decay_epsilon()

    assert learner.epsilon == pytest.approx(0.5)


def test_epsilon_decay_respects_minimum():
    learner = SARSA(
        epsilon=0.2,
        epsilon_decay=0.5,
        min_epsilon=0.1,
    )

    learner.decay_epsilon()
    learner.decay_epsilon()

    assert learner.epsilon == pytest.approx(0.1)


def test_deterministic_selection_ignores_epsilon_and_selects_first_best():
    learner = SARSA(epsilon=1.0, seed=42)
    learner.update("A", "right", 10.0, "B", "left")
    learner.update("A", "up", 10.0, "B", "left")

    for _ in range(10):
        assert learner.choose_action(
            "A", ["left", "right", "up"], deterministic=True
        ) == "right"

    assert learner.epsilon == 1.0



def test_deterministic_selection_does_not_explore():
    learner = SARSA(epsilon=1.0, seed=42)

    assert learner.choose_action(
        "A", ["left", "right"], deterministic=True
    ) == "left"

@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_deterministic_selection_rejects_non_boolean_values(value):
    learner = SARSA()

    with pytest.raises(TypeError):
        learner.choose_action("A", ["left", "right"], deterministic=value)
