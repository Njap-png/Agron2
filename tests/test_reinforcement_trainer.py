"""Tests for reinforcement training and deterministic evaluation."""

import pytest

from core.learning.reinforcement.interfaces import EnvironmentInterface
from core.learning.reinforcement.q_learning import QLearning
from core.learning.reinforcement.sarsa import SARSA
from core.learning.reinforcement.dqn import DQN
from core.learning.reinforcement.reinforce import REINFORCE
from core.learning.reinforcement.agents.tabular import TabularAgent
from core.learning.reinforcement.agents.dqn import DQNAgent
from core.learning.reinforcement.agents.reinforce import REINFORCEAgent
from core.learning.reinforcement.trainer import ReinforcementTrainer
from core.learning.reinforcement.evaluator import ReinforcementEvaluator


ACTIONS = ("left", "right")


class ScriptedEnvironment(EnvironmentInterface):
    """Small deterministic environment for lifecycle tests."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.step_index = 0
        self.actions = []
        self.seeds = []
        self.close_calls = 0

    def reset(self, seed=None):
        self.step_index = 0
        self.seeds.append(seed)
        return (0.1, 0.2), {"reset": True}

    def step(self, action):
        self.actions.append(action)

        if self.step_index >= len(self.steps):
            raise RuntimeError("Scripted environment ran out of steps.")

        result = self.steps[self.step_index]
        self.step_index += 1
        return result

    def close(self):
        self.close_calls += 1


def terminal_step(reward=1.0):
    return ((0.3, 0.4), reward, True, False, {"finished": True})


def continuing_step(reward=1.0):
    return ((0.3, 0.4), reward, False, False, {"finished": False})


def truncated_step(reward=1.0):
    return ((0.3, 0.4), reward, False, True, {"time_limit": True})


def make_reinforce_agent():
    algorithm = REINFORCE(
        observation_dim=2,
        action_dim=2,
        hidden_dims=(8,),
        seed=42,
    )
    return REINFORCEAgent(algorithm, ACTIONS)


def test_q_learning_trains_each_transition_and_decays_epsilon():
    environment = ScriptedEnvironment([terminal_step(reward=3.0)])
    algorithm = QLearning(
        learning_rate=1.0,
        discount_factor=0.0,
        epsilon=0.8,
        epsilon_decay=0.5,
    )
    agent = TabularAgent(algorithm, ACTIONS)
    trainer = ReinforcementTrainer(environment, agent)

    result = trainer.train_episode(seed=17)

    assert result.episode.total_reward == 3.0
    assert result.episode.total_steps == 1
    assert result.episode.terminated is True
    assert result.episode.truncated is False
    assert len(result.learning_metrics) == 1
    assert algorithm.get_q_value((0.1, 0.2), environment.actions[0]) == 3.0
    assert result.epsilon == pytest.approx(0.4)
    assert environment.seeds == [17]


def test_sarsa_selects_next_action_once_and_reuses_it(monkeypatch):
    environment = ScriptedEnvironment([
        continuing_step(reward=1.0),
        terminal_step(reward=2.0),
    ])
    algorithm = SARSA(learning_rate=1.0, discount_factor=0.0)
    agent = TabularAgent(algorithm, ACTIONS)
    selected_actions = iter(["left", "right"])
    selection_calls = []
    observed_contexts = []
    original_observe = agent.observe

    def select_action(observation, deterministic=False):
        selection_calls.append(observation)
        return next(selected_actions)

    def observe(transition, **context):
        observed_contexts.append(context.copy())
        return original_observe(transition, **context)

    monkeypatch.setattr(agent, "select_action", select_action)
    monkeypatch.setattr(agent, "observe", observe)

    trainer = ReinforcementTrainer(environment, agent)
    result = trainer.train_episode()

    assert environment.actions == ["left", "right"]
    assert len(selection_calls) == 2
    assert observed_contexts[0] == {"next_action": "right"}
    assert observed_contexts[1] == {}
    assert result.episode.total_steps == 2
    assert result.episode.terminated is True
    assert len(result.learning_metrics) == 2


def test_sarsa_selects_bootstrap_action_on_truncation():
    environment = ScriptedEnvironment([continuing_step()])
    algorithm = SARSA(learning_rate=1.0, discount_factor=0.5)
    agent = TabularAgent(algorithm, ACTIONS)
    selected = []
    original_select = agent.select_action

    def record_selection(observation, deterministic=False):
        action = original_select(observation, deterministic=deterministic)
        selected.append(action)
        return action

    agent.select_action = record_selection

    trainer = ReinforcementTrainer(
        environment,
        agent,
        max_steps=1,
    )
    result = trainer.train_episode()

    assert result.episode.truncated is True
    assert result.episode.terminated is False
    assert len(selected) == 2
    assert len(result.learning_metrics) == 1


def test_dqn_stores_transition_and_learns():
    environment = ScriptedEnvironment([terminal_step(reward=2.0)])
    algorithm = DQN(
        observation_dim=2,
        action_dim=2,
        batch_size=1,
        seed=42,
    )
    agent = DQNAgent(algorithm, ACTIONS)
    trainer = ReinforcementTrainer(environment, agent)

    result = trainer.train_episode()

    assert result.episode.terminated is True
    assert len(algorithm.replay_buffer) == 1
    stored = algorithm.replay_buffer.sample(1)[0]
    assert stored.terminated is True
    assert stored.truncated is False
    assert len(result.learning_metrics) == 1
    assert result.learning_metrics[0]["updates"] == 1.0


def test_dqn_preserves_truncation_and_does_not_mark_termination():
    environment = ScriptedEnvironment([continuing_step()])
    algorithm = DQN(
        observation_dim=2,
        action_dim=2,
        batch_size=8,
        seed=42,
    )
    agent = DQNAgent(algorithm, ACTIONS)
    trainer = ReinforcementTrainer(environment, agent, max_steps=1)

    result = trainer.train_episode()

    assert result.episode.truncated is True
    assert result.episode.terminated is False
    stored = algorithm.replay_buffer.sample(1)[0]
    assert stored.terminated is False
    assert stored.truncated is True
    assert result.learning_metrics == ()


def test_reinforce_learns_only_after_genuine_termination():
    environment = ScriptedEnvironment([
        continuing_step(reward=1.0),
        terminal_step(reward=2.0),
    ])
    agent = make_reinforce_agent()
    trainer = ReinforcementTrainer(environment, agent)

    result = trainer.train_episode()

    assert result.episode.terminated is True
    assert result.episode.total_steps == 2
    assert agent.algorithm.update_count == 1
    assert agent.algorithm.episode_rewards == []
    assert len(result.learning_metrics) == 1


def test_reinforce_discards_episode_when_environment_truncates():
    environment = ScriptedEnvironment([continuing_step()])
    agent = make_reinforce_agent()
    trainer = ReinforcementTrainer(environment, agent, max_steps=1)

    result = trainer.train_episode()

    assert result.episode.truncated is True
    assert result.episode.terminated is False
    assert agent.algorithm.update_count == 0
    assert agent.algorithm.episode_rewards == []
    assert agent._episode_complete is False
    assert result.learning_metrics == ()


def test_reinforce_discards_incomplete_episode_after_environment_error():
    environment = ScriptedEnvironment([continuing_step(reward=1.0)])
    agent = make_reinforce_agent()
    trainer = ReinforcementTrainer(environment, agent)

    with pytest.raises(RuntimeError, match="ran out of steps"):
        trainer.train_episode()

    assert agent.algorithm.episode_rewards == []
    assert agent._episode_complete is False


def test_reinforce_preserves_completed_episode_when_learning_fails():
    environment = ScriptedEnvironment([terminal_step(reward=2.0)])
    agent = make_reinforce_agent()
    trainer = ReinforcementTrainer(environment, agent)

    original_update = agent.algorithm.update

    def failing_update():
        raise RuntimeError("Simulated temporary learning failure.")

    agent.algorithm.update = failing_update

    with pytest.raises(RuntimeError, match="temporary learning failure"):
        trainer.train_episode()

    assert agent._episode_complete is True
    assert agent.algorithm.episode_rewards == [2.0]

    agent.algorithm.update = original_update
    metrics = agent.learn()

    assert metrics is not None
    assert agent._episode_complete is False
    assert agent.algorithm.episode_rewards == []
    assert agent.algorithm.update_count == 1


def test_training_does_not_close_environment_automatically():
    environment = ScriptedEnvironment([terminal_step()])
    agent = TabularAgent(QLearning(), ACTIONS)
    trainer = ReinforcementTrainer(environment, agent)

    trainer.train(episodes=2)

    assert environment.close_calls == 0


def test_train_uses_consecutive_episode_seeds():
    environment = ScriptedEnvironment([terminal_step()])
    agent = TabularAgent(QLearning(), ACTIONS)
    trainer = ReinforcementTrainer(environment, agent)

    trainer.train(episodes=3, seed=100)

    assert environment.seeds == [100, 101, 102]


def test_train_rejects_invalid_episode_count():
    environment = ScriptedEnvironment([terminal_step()])
    agent = TabularAgent(QLearning(), ACTIONS)
    trainer = ReinforcementTrainer(environment, agent)

    with pytest.raises(TypeError, match="episodes"):
        trainer.train(episodes=True)

    with pytest.raises(ValueError, match="greater than zero"):
        trainer.train(episodes=0)


def test_trainer_rejects_unconfigured_neural_agent():
    environment = ScriptedEnvironment([terminal_step()])
    agent = DQNAgent(DQN(), ACTIONS)

    with pytest.raises(RuntimeError, match="configured"):
        ReinforcementTrainer(environment, agent)


def test_evaluator_is_deterministic_and_does_not_train_tabular_agent():
    environment = ScriptedEnvironment([terminal_step()])
    algorithm = QLearning(epsilon=1.0, epsilon_decay=0.5)
    agent = TabularAgent(algorithm, ACTIONS)
    before = dict(algorithm.q_table)
    evaluator = ReinforcementEvaluator(environment, agent)

    results = evaluator.evaluate(episodes=2, seed=5)

    assert len(results) == 2
    assert environment.seeds == [5, 6]
    assert algorithm.epsilon == 1.0
    assert algorithm.q_table == before
    assert environment.close_calls == 0


def test_evaluator_does_not_collect_reinforce_experience():
    environment = ScriptedEnvironment([terminal_step()])
    agent = make_reinforce_agent()
    evaluator = ReinforcementEvaluator(environment, agent)

    result = evaluator.evaluate_episode()

    assert result.terminated is True
    assert agent.algorithm.episode_rewards == []
    assert agent.algorithm.update_count == 0
    assert agent._episode_complete is False


def test_evaluator_does_not_change_dqn_replay_or_epsilon():
    environment = ScriptedEnvironment([terminal_step()])
    algorithm = DQN(
        observation_dim=2,
        action_dim=2,
        epsilon=0.8,
        epsilon_decay=0.5,
        seed=42,
    )
    agent = DQNAgent(algorithm, ACTIONS)
    evaluator = ReinforcementEvaluator(environment, agent)

    evaluator.evaluate_episode()

    assert len(algorithm.replay_buffer) == 0
    assert algorithm.epsilon == pytest.approx(0.8)


def test_evaluator_close_is_explicit_and_idempotent():
    environment = ScriptedEnvironment([terminal_step()])
    agent = TabularAgent(QLearning(), ACTIONS)
    evaluator = ReinforcementEvaluator(environment, agent)

    evaluator.close()
    evaluator.close()

    assert evaluator.is_closed is True
    assert environment.close_calls == 1

    with pytest.raises(RuntimeError, match="closed"):
        evaluator.evaluate_episode()


def test_trainer_rejects_invalid_max_steps():
    environment = ScriptedEnvironment([terminal_step()])
    agent = TabularAgent(QLearning(), ACTIONS)

    with pytest.raises(TypeError, match="max_steps"):
        ReinforcementTrainer(environment, agent, max_steps=True)

    with pytest.raises(ValueError, match="greater than zero"):
        ReinforcementTrainer(environment, agent, max_steps=0)
