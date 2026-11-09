import logging

import pytest

from core.learning.reinforcement.interfaces import EnvironmentInterface
from core.learning.reinforcement.q_learning import QLearning
from core.learning.reinforcement.agents.tabular import TabularAgent
from core.learning.reinforcement.trainer import ReinforcementTrainer


ACTIONS = ("left", "right")


class LoggingEnvironment(EnvironmentInterface):
    def __init__(self, fail=False):
        self.fail = fail

    def reset(self, seed=None):
        return (0.1, 0.2), {}

    def step(self, action):
        if self.fail:
            raise RuntimeError("Simulated environment failure.")
        return (0.3, 0.4), 2.0, True, False, {}

    def close(self):
        pass


def create_trainer(fail=False):
    environment = LoggingEnvironment(fail=fail)
    agent = TabularAgent(QLearning(), ACTIONS)
    return ReinforcementTrainer(environment, agent)


def test_successful_episode_logs_completion(caplog):
    trainer = create_trainer()

    with caplog.at_level(
        logging.INFO,
        logger="agron.learning.reinforcement.trainer",
    ):
        result = trainer.train_episode(seed=42)

    assert result.episode.total_reward == 2.0
    assert any(
        "Reinforcement episode completed" in record.message
        for record in caplog.records
    )


def test_episode_start_is_logged(caplog):
    trainer = create_trainer()

    with caplog.at_level(
        logging.DEBUG,
        logger="agron.learning.reinforcement.trainer",
    ):
        trainer.train_episode(seed=42)

    assert any(
        "Starting reinforcement episode" in record.message
        for record in caplog.records
    )


def test_episode_failure_is_logged_and_reraised(caplog):
    trainer = create_trainer(fail=True)

    with caplog.at_level(
        logging.ERROR,
        logger="agron.learning.reinforcement.trainer",
    ):
        with pytest.raises(RuntimeError, match="Simulated environment failure"):
            trainer.train_episode()

    assert any(
        "Reinforcement episode failed" in record.message
        for record in caplog.records
    )
    assert any(
        record.exc_info is not None
        for record in caplog.records
    )


def test_training_batch_logs_completion(caplog):
    trainer = create_trainer()

    with caplog.at_level(
        logging.INFO,
        logger="agron.learning.reinforcement.trainer",
    ):
        results = trainer.train(episodes=2, seed=10)

    assert len(results) == 2
    assert any(
        "Reinforcement training batch completed" in record.message
        for record in caplog.records
    )


def test_training_batch_failure_is_logged_and_reraised(caplog):
    trainer = create_trainer(fail=True)

    with caplog.at_level(
        logging.ERROR,
        logger="agron.learning.reinforcement.trainer",
    ):
        with pytest.raises(RuntimeError, match="Simulated environment failure"):
            trainer.train(episodes=2)

    assert any(
        "Reinforcement training batch failed" in record.message
        for record in caplog.records
    )
