import pytest

from core.learning.reinforcement.agents import ReinforcementAgentInterface
from core.learning.reinforcement.agents.reinforce import REINFORCEAgent
from core.learning.reinforcement.reinforce import REINFORCE
from core.learning.reinforcement.transitions import Transition


ACTIONS = ("left", "right")


def make_agent(**kwargs):
    algorithm = REINFORCE(
        observation_dim=4,
        action_dim=len(ACTIONS),
        seed=42,
        **kwargs,
    )
    return REINFORCEAgent(algorithm, ACTIONS)


def make_transition(
    action="left",
    reward=1.0,
    terminated=False,
    truncated=False,
):
    return Transition(
        state=[0.1, 0.2, 0.3, 0.4],
        action=action,
        reward=reward,
        next_state=[0.2, 0.3, 0.4, 0.5],
        terminated=terminated,
        truncated=truncated,
    )


def test_reinforce_agent_implements_shared_interface():
    agent = make_agent()

    assert isinstance(agent, ReinforcementAgentInterface)
    assert agent.agent_name == "reinforce"
    assert agent.is_configured


def test_unconfigured_algorithm_is_reported():
    algorithm = REINFORCE()
    agent = REINFORCEAgent(algorithm, ACTIONS)

    assert not agent.is_configured


def test_constructor_rejects_wrong_algorithm():
    with pytest.raises(TypeError, match="REINFORCE"):
        REINFORCEAgent(object(), ACTIONS)


@pytest.mark.parametrize("actions", [None, "left", 3, {}])
def test_constructor_rejects_invalid_action_containers(actions):
    with pytest.raises(TypeError, match="list or tuple"):
        REINFORCEAgent(REINFORCE(4, 2), actions)


def test_constructor_rejects_empty_actions():
    with pytest.raises(ValueError, match="At least one action"):
        REINFORCEAgent(REINFORCE(4, 2), [])


def test_constructor_rejects_unhashable_actions():
    with pytest.raises(TypeError, match="hashable"):
        REINFORCEAgent(REINFORCE(4, 2), ["left", []])


def test_constructor_rejects_duplicate_actions():
    with pytest.raises(ValueError, match="unique"):
        REINFORCEAgent(REINFORCE(4, 2), ["left", "left"])


def test_constructor_checks_configured_action_dimension():
    with pytest.raises(ValueError, match="action dimension"):
        REINFORCEAgent(REINFORCE(4, 3), ACTIONS)


def test_configure_sets_observation_and_action_dimensions():
    algorithm = REINFORCE()
    agent = REINFORCEAgent(algorithm, ACTIONS)

    agent.configure(4)

    assert agent.is_configured
    assert algorithm.observation_dim == 4
    assert algorithm.action_dim == 2


@pytest.mark.parametrize("dimension", [True, 2.5, "4", None])
def test_configure_rejects_non_integer_observation_dimension(dimension):
    agent = REINFORCEAgent(REINFORCE(), ACTIONS)

    with pytest.raises(TypeError, match="observation_dim"):
        agent.configure(dimension)


@pytest.mark.parametrize("dimension", [0, -1])
def test_configure_rejects_non_positive_observation_dimension(dimension):
    agent = REINFORCEAgent(REINFORCE(), ACTIONS)

    with pytest.raises(ValueError, match="positive"):
        agent.configure(dimension)


def test_configure_rejects_second_configuration():
    agent = make_agent()

    with pytest.raises(RuntimeError, match="already configured"):
        agent.configure(4)


def test_select_action_maps_algorithm_index_to_environment_action(
    monkeypatch,
):
    agent = make_agent()

    monkeypatch.setattr(
        agent.algorithm,
        "select_action",
        lambda observation, deterministic=False: (1, -0.5),
    )

    assert agent.select_action([0.1, 0.2, 0.3, 0.4]) == "right"


def test_select_action_forwards_deterministic_flag(monkeypatch):
    agent = make_agent()
    received = {}

    def fake_select_action(observation, deterministic=False):
        received["observation"] = observation
        received["deterministic"] = deterministic
        return 0, -0.2

    monkeypatch.setattr(
        agent.algorithm,
        "select_action",
        fake_select_action,
    )

    assert agent.select_action(
        [0.1, 0.2, 0.3, 0.4],
        deterministic=True,
    ) == "left"

    assert received["deterministic"] is True


@pytest.mark.parametrize("invalid_index", [True, -1, 2, 0.5, "0"])
def test_select_action_rejects_invalid_algorithm_indices(
    monkeypatch,
    invalid_index,
):
    agent = make_agent()

    monkeypatch.setattr(
        agent.algorithm,
        "select_action",
        lambda observation, deterministic=False: (invalid_index, -0.5),
    )

    with pytest.raises(RuntimeError, match="outside the configured range"):
        agent.select_action([0.1, 0.2, 0.3, 0.4])


def test_select_action_rejects_action_after_episode_completion(monkeypatch):
    agent = make_agent()
    agent.observe(make_transition(terminated=True))

    with pytest.raises(RuntimeError, match="episode is complete"):
        agent.select_action([0.1, 0.2, 0.3, 0.4])


def test_observe_maps_environment_action_to_algorithm_index(monkeypatch):
    agent = make_agent()
    received = {}

    def fake_remember(**kwargs):
        received.update(kwargs)

    monkeypatch.setattr(agent.algorithm, "remember", fake_remember)

    agent.observe(make_transition(action="right", reward=2.5))

    assert received["action"] == 1
    assert received["reward"] == 2.5
    assert received["observation"] == [0.1, 0.2, 0.3, 0.4]


def test_observe_requires_transition_instance():
    agent = make_agent()

    with pytest.raises(TypeError, match="Transition"):
        agent.observe(object())


def test_observe_rejects_unknown_context():
    agent = make_agent()

    with pytest.raises(TypeError, match="context"):
        agent.observe(make_transition(), extra=True)


def test_observe_rejects_unknown_environment_action():
    agent = make_agent()

    with pytest.raises(ValueError, match="not available"):
        agent.observe(make_transition(action="up"))


def test_truncated_only_transition_is_rejected_without_storing_it():
    agent = make_agent()

    with pytest.raises(ValueError, match="truncated-only"):
        agent.observe(make_transition(truncated=True))

    assert agent.algorithm.episode_rewards == []
    assert not agent._episode_complete


def test_terminal_transition_marks_episode_complete():
    agent = make_agent()

    agent.observe(make_transition(terminated=True))

    assert agent._episode_complete
    assert len(agent.algorithm.episode_rewards) == 1


def test_transition_with_both_terminal_flags_is_accepted():
    agent = make_agent()

    agent.observe(
        make_transition(terminated=True, truncated=True)
    )

    assert agent._episode_complete
    assert len(agent.algorithm.episode_rewards) == 1


def test_non_terminal_transition_does_not_complete_episode():
    agent = make_agent()

    agent.observe(make_transition())

    assert not agent._episode_complete
    assert agent.learn() is None


def test_learning_before_episode_completion_does_not_update(monkeypatch):
    agent = make_agent()
    calls = []

    monkeypatch.setattr(
        agent.algorithm,
        "update",
        lambda: calls.append("update"),
    )

    agent.observe(make_transition())

    assert agent.learn() is None
    assert calls == []


def test_successful_learning_updates_and_clears_episode():
    agent = make_agent()

    agent.observe(make_transition(reward=1.0))
    agent.observe(
        make_transition(action="right", reward=0.5, terminated=True)
    )

    metrics = agent.learn()

    assert metrics is not None
    assert metrics["updates"] == 1.0
    assert agent.algorithm.update_count == 1
    assert agent.algorithm.episode_rewards == []
    assert not agent._episode_complete


def test_failed_learning_preserves_complete_episode(monkeypatch):
    agent = make_agent()
    agent.observe(make_transition(terminated=True))

    original_rewards = list(agent.algorithm.episode_rewards)

    def failing_update():
        raise RuntimeError("Simulated update failure.")

    monkeypatch.setattr(agent.algorithm, "update", failing_update)

    with pytest.raises(RuntimeError, match="Simulated update failure"):
        agent.learn()

    assert agent._episode_complete
    assert agent.algorithm.episode_rewards == original_rewards


def test_learning_can_be_retried_after_failure(monkeypatch):
    agent = make_agent()
    agent.observe(make_transition(terminated=True))
    calls = []

    def successful_retry():
        calls.append("update")
        agent.algorithm.reset_episode()
        return {"loss": 0.5, "updates": 1.0}

    monkeypatch.setattr(agent.algorithm, "update", successful_retry)

    metrics = agent.learn()

    assert metrics == {"loss": 0.5, "updates": 1.0}
    assert calls == ["update"]
    assert not agent._episode_complete


def test_reset_preserves_episode_experience():
    agent = make_agent()
    agent.observe(make_transition(terminated=True))

    rewards_before = list(agent.algorithm.episode_rewards)

    agent.reset()

    assert agent.algorithm.episode_rewards == rewards_before
    assert agent._episode_complete


def test_discard_episode_clears_all_collected_experience():
    agent = make_agent()
    agent.observe(make_transition())
    agent.observe(make_transition(terminated=True))

    agent.discard_episode()

    assert agent.algorithm.episode_observations == []
    assert agent.algorithm.episode_actions == []
    assert agent.algorithm.episode_rewards == []
    assert agent.algorithm.episode_log_probabilities == []
    assert not agent._episode_complete


def test_new_transition_is_rejected_after_episode_completion():
    agent = make_agent()
    agent.observe(make_transition(terminated=True))

    with pytest.raises(RuntimeError, match="episode is complete"):
        agent.observe(make_transition())


def test_discard_allows_a_new_episode():
    agent = make_agent()
    agent.observe(make_transition(terminated=True))
    agent.discard_episode()

    agent.observe(make_transition())

    assert len(agent.algorithm.episode_rewards) == 1
    assert not agent._episode_complete
