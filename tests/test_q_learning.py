import pytest

from core.learning.reinforcement.q_learning import QLearning


def test_q_learning_can_be_created():
    learner = QLearning()
    assert learner is not None


def test_q_values_start_at_zero():
    learner = QLearning()
    assert learner.get_q_value("state_a", "left") == 0.0


def test_q_learning_stores_updated_values():
    learner = QLearning(learning_rate=1.0, discount_factor=0.0)

    learner.update("A", "left", 5.0, "B", ["left", "right"])

    assert learner.get_q_value("A", "left") == 5.0


def test_q_learning_uses_learning_rate():
    learner = QLearning(learning_rate=0.5, discount_factor=0.0)

    learner.update("A", "left", 10.0, "B", ["left"])

    assert learner.get_q_value("A", "left") == 5.0


def test_q_learning_uses_future_rewards():
    learner = QLearning(learning_rate=1.0, discount_factor=0.9)

    learner.update("B", "left", 0.0, "C", ["left"])
    learner.update("B", "right", 10.0, "C", ["left"])
    learner.update("A", "left", 2.0, "B", ["left", "right"])

    assert learner.get_q_value("A", "left") == pytest.approx(11.0)


def test_terminal_state_does_not_bootstrap():
    learner = QLearning(learning_rate=1.0, discount_factor=0.9)

    learner.update("B", "left", 100.0, "C", ["left"])
    learner.update(
        "A", "left", 5.0, "B", [], terminated=True
    )

    assert learner.get_q_value("A", "left") == 5.0


def test_non_terminal_state_bootstraps():
    learner = QLearning(learning_rate=1.0, discount_factor=0.5)

    learner.update("B", "left", 10.0, "C", ["left"])
    learner.update("A", "left", 2.0, "B", ["left"])

    assert learner.get_q_value("A", "left") == 7.0


def test_epsilon_zero_selects_best_action():
    learner = QLearning(epsilon=0.0)

    learner.update("A", "right", 10.0, "B", ["left"])

    assert learner.choose_action("A", ["left", "right"]) == "right"


def test_epsilon_one_selects_an_available_action():
    learner = QLearning(epsilon=1.0, seed=42)

    action = learner.choose_action("A", ["left", "right"])

    assert action in ["left", "right"]


def test_action_selection_rejects_empty_actions():
    learner = QLearning()

    with pytest.raises(ValueError):
        learner.choose_action("A", [])


def test_action_selection_rejects_duplicate_actions():
    learner = QLearning()

    with pytest.raises(ValueError):
        learner.choose_action("A", ["left", "left"])


def test_action_selection_is_reproducible():
    first = QLearning(epsilon=1.0, seed=42)
    second = QLearning(epsilon=1.0, seed=42)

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
            QLearning(learning_rate=value)


def test_discount_factor_must_be_between_zero_and_one():
    for value in [-0.1, 1.1]:
        with pytest.raises(ValueError):
            QLearning(discount_factor=value)


def test_epsilon_must_be_between_zero_and_one():
    for value in [-0.1, 1.1]:
        with pytest.raises(ValueError):
            QLearning(epsilon=value)


def test_learning_rate_rejects_boolean():
    with pytest.raises(TypeError):
        QLearning(learning_rate=True)


def test_q_learning_rejects_non_finite_parameters():
    for value in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError):
            QLearning(learning_rate=value)


def test_update_rejects_non_finite_reward():
    learner = QLearning()

    with pytest.raises(ValueError):
        learner.update("A", "left", float("nan"), "B", ["left"])


def test_epsilon_decay_reduces_exploration():
    learner = QLearning(
        epsilon=1.0,
        epsilon_decay=0.5,
        min_epsilon=0.1,
    )

    learner.decay_epsilon()

    assert learner.epsilon == pytest.approx(0.5)


def test_epsilon_decay_respects_minimum():
    learner = QLearning(
        epsilon=0.2,
        epsilon_decay=0.5,
        min_epsilon=0.1,
    )

    learner.decay_epsilon()
    learner.decay_epsilon()

    assert learner.epsilon == pytest.approx(0.1)


def test_deterministic_selection_ignores_epsilon_and_selects_first_best():
    learner = QLearning(epsilon=1.0, seed=42)
    learner.update("A", "right", 10.0, "B", ["left"])
    learner.update("A", "up", 10.0, "B", ["left"])

    for _ in range(10):
        assert learner.choose_action(
            "A", ["left", "right", "up"], deterministic=True
        ) == "right"

    assert learner.epsilon == 1.0



def test_deterministic_selection_does_not_explore():
    learner = QLearning(epsilon=1.0, seed=42)

    assert learner.choose_action(
        "A", ["left", "right"], deterministic=True
    ) == "left"

@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_deterministic_selection_rejects_non_boolean_values(value):
    learner = QLearning()

    with pytest.raises(TypeError):
        learner.choose_action("A", ["left", "right"], deterministic=value)
