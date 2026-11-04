import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner
from core.learning.gan_evaluation import GANEvaluator
from core.learning.gan_checkpoint import GANCheckpointManager


class TestGANTrainingEarlyStopping(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

        self.model = GenerativeAdversarialNetwork(
            noise_dim=8,
            data_dim=4,
            hidden_dim=16,
        )

        self.trainer = self.make_trainer(self.model)
        self.runner = GANTrainingRunner(self.trainer)
        self.evaluator = GANEvaluator(self.model)

        self.training_data = torch.randn(16, 4)
        self.evaluation_data = torch.randn(8, 4)

    @staticmethod
    def make_trainer(model):
        return GANTrainer(
            model,
            torch.optim.Adam(model.generator.parameters(), lr=0.001),
            torch.optim.Adam(model.discriminator.parameters(), lr=0.001),
        )

    @staticmethod
    def evaluation_metrics(mean_distance):
        return {
            "real_score_mean": 0.6,
            "fake_score_mean": 0.4,
            "real_accuracy": 0.7,
            "fake_accuracy": 0.6,
            "discriminator_accuracy": 0.65,
            "feature_mean_l2_distance": mean_distance,
            "feature_std_l2_distance": 0.5,
            "real_feature_std_mean": 0.8,
            "fake_feature_std_mean": 0.7,
            "feature_diversity_ratio": 0.9,
        }

    def run_with_scores(
        self,
        scores,
        directory,
        **kwargs,
    ):
        best_path = Path(directory) / "best.pt"

        with patch.object(
            self.evaluator,
            "evaluate",
            side_effect=[
                self.evaluation_metrics(score)
                for score in scores
            ],
        ):
            self.runner.fit(
                self.training_data,
                epochs=len(scores),
                batch_size=4,
                evaluator=self.evaluator,
                evaluation_data=self.evaluation_data,
                early_stopping_metric="feature_mean",
                early_stopping_patience=kwargs.get("patience", 5),
                best_checkpoint_path=best_path,
                checkpoint_path=kwargs.get("checkpoint_path"),
                restore_best=kwargs.get("restore_best", False),
            )

        return best_path

    def test_early_stopping_is_disabled_by_default(self):
        self.runner.fit(
            self.training_data,
            epochs=3,
            batch_size=4,
        )

        self.assertIsNone(self.runner.early_stopping)
        self.assertEqual(len(self.runner.history), 3)

    def test_stops_after_configured_patience(self):
        with tempfile.TemporaryDirectory() as directory:
            best_path = self.run_with_scores(
                [0.5, 0.6, 0.7, 0.8],
                directory,
                patience=2,
            )

            self.assertEqual(len(self.runner.history), 3)
            self.assertEqual(len(self.runner.evaluation_history), 3)
            self.assertEqual(self.runner.early_stopping.bad_epochs, 2)
            self.assertTrue(self.runner.early_stopping.should_stop)
            self.assertTrue(best_path.is_file())

    def test_best_checkpoint_is_saved_on_improvement(self):
        with tempfile.TemporaryDirectory() as directory:
            best_path = self.run_with_scores(
                [0.5, 0.3, 0.4],
                directory,
            )

            self.assertTrue(best_path.is_file())

            best_runner = GANTrainingRunner(
                self.make_trainer(
                    GenerativeAdversarialNetwork(
                        noise_dim=8,
                        data_dim=4,
                        hidden_dim=16,
                    )
                )
            )

            GANCheckpointManager.load(best_runner, best_path)

            self.assertEqual(len(best_runner.history), 2)
            self.assertEqual(
                best_runner.evaluation_history[-1][
                    "feature_mean_l2_distance"
                ],
                0.3,
            )

    def test_latest_and_best_checkpoints_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            latest_path = Path(directory) / "latest.pt"

            best_path = self.run_with_scores(
                [0.2, 0.4],
                directory,
                checkpoint_path=latest_path,
            )

            self.assertTrue(latest_path.is_file())
            self.assertTrue(best_path.is_file())
            self.assertNotEqual(
                latest_path.resolve(),
                best_path.resolve(),
            )

            latest_runner = GANTrainingRunner(
                self.make_trainer(
                    GenerativeAdversarialNetwork(
                        noise_dim=8,
                        data_dim=4,
                        hidden_dim=16,
                    )
                )
            )
            best_runner = GANTrainingRunner(
                self.make_trainer(
                    GenerativeAdversarialNetwork(
                        noise_dim=8,
                        data_dim=4,
                        hidden_dim=16,
                    )
                )
            )

            GANCheckpointManager.load(latest_runner, latest_path)
            GANCheckpointManager.load(best_runner, best_path)

            self.assertEqual(len(latest_runner.history), 2)
            self.assertEqual(len(best_runner.history), 1)

    def test_restore_best_false_leaves_latest_model_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            latest_path = Path(directory) / "latest.pt"

            self.run_with_scores(
                [0.2, 0.4],
                directory,
                checkpoint_path=latest_path,
                restore_best=False,
            )

            latest_runner = GANTrainingRunner(
                self.make_trainer(
                    GenerativeAdversarialNetwork(
                        noise_dim=8,
                        data_dim=4,
                        hidden_dim=16,
                    )
                )
            )

            GANCheckpointManager.load(latest_runner, latest_path)

            self.assertEqual(
                self.runner.history,
                latest_runner.history,
            )

            for current, saved in zip(
                self.model.parameters(),
                latest_runner.trainer.model.parameters(),
            ):
                self.assertTrue(torch.equal(current, saved))

    def test_restore_best_true_restores_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            best_path = self.run_with_scores(
                [0.2, 0.4],
                directory,
                restore_best=True,
            )

            best_runner = GANTrainingRunner(
                self.make_trainer(
                    GenerativeAdversarialNetwork(
                        noise_dim=8,
                        data_dim=4,
                        hidden_dim=16,
                    )
                )
            )

            GANCheckpointManager.load(best_runner, best_path)

            self.assertEqual(
                self.runner.history,
                best_runner.history,
            )
            self.assertEqual(
                self.runner.evaluation_history,
                best_runner.evaluation_history,
            )

            for current, saved in zip(
                self.model.parameters(),
                best_runner.trainer.model.parameters(),
            ):
                self.assertTrue(torch.equal(current, saved))

    def test_rejects_invalid_early_stopping_settings(self):
        with self.assertRaises(ValueError):
            self.runner.fit(
                self.training_data,
                epochs=1,
                batch_size=4,
                evaluator=self.evaluator,
                evaluation_data=self.evaluation_data,
                early_stopping_metric="feature_mean",
                early_stopping_patience=0,
                best_checkpoint_path="best.pt",
            )

        with self.assertRaises(ValueError):
            self.runner.fit(
                self.training_data,
                epochs=1,
                batch_size=4,
                evaluator=self.evaluator,
                evaluation_data=self.evaluation_data,
                early_stopping_metric="unknown",
                best_checkpoint_path="best.pt",
            )

    def test_rejects_best_restoration_without_early_stopping(self):
        with self.assertRaises(ValueError):
            self.runner.fit(
                self.training_data,
                epochs=1,
                batch_size=4,
                restore_best=True,
            )

    def test_resume_preserves_early_stopping_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            latest_path = Path(directory) / "latest.pt"
            best_path = Path(directory) / "best.pt"

            with patch.object(
                self.evaluator,
                "evaluate",
                return_value=self.evaluation_metrics(0.5),
            ):
                self.runner.fit(
                    self.training_data,
                    epochs=1,
                    batch_size=4,
                    evaluator=self.evaluator,
                    evaluation_data=self.evaluation_data,
                    early_stopping_metric="feature_mean",
                    early_stopping_patience=3,
                    best_checkpoint_path=best_path,
                    checkpoint_path=latest_path,
                )

            resumed_model = GenerativeAdversarialNetwork(
                noise_dim=8,
                data_dim=4,
                hidden_dim=16,
            )
            resumed_runner = GANTrainingRunner(
                self.make_trainer(resumed_model)
            )

            GANCheckpointManager.load(resumed_runner, latest_path)

            self.assertEqual(
                resumed_runner.early_stopping.best_epoch,
                1,
            )
            self.assertEqual(
                resumed_runner.early_stopping.bad_epochs,
                0,
            )

            resumed_evaluator = GANEvaluator(resumed_model)

            with patch.object(
                resumed_evaluator,
                "evaluate",
                side_effect=[
                    self.evaluation_metrics(0.6),
                    self.evaluation_metrics(0.7),
                    self.evaluation_metrics(0.8),
                ],
            ):
                resumed_runner.fit(
                    self.training_data,
                    epochs=3,
                    batch_size=4,
                    evaluator=resumed_evaluator,
                    evaluation_data=self.evaluation_data,
                    early_stopping_metric="feature_mean",
                    early_stopping_patience=3,
                    best_checkpoint_path=best_path,
                    checkpoint_path=latest_path,
                )

            self.assertEqual(len(resumed_runner.history), 4)
            self.assertEqual(
                resumed_runner.early_stopping.bad_epochs,
                3,
            )
            self.assertTrue(resumed_runner.early_stopping.should_stop)


if __name__ == "__main__":
    unittest.main()
