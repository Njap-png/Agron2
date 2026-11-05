import csv
import unittest

import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner
from core.learning.gan_evaluation import GANEvaluator
from core.learning.gan_checkpoint import GANCheckpointManager


class TestGANTrainingEvaluation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

        self.model = GenerativeAdversarialNetwork(
            noise_dim=8,
            data_dim=4,
            hidden_dim=16,
        )

        self.trainer = GANTrainer(
            self.model,
            torch.optim.Adam(
                self.model.generator.parameters(),
                lr=0.001,
            ),
            torch.optim.Adam(
                self.model.discriminator.parameters(),
                lr=0.001,
            ),
        )

        self.runner = GANTrainingRunner(self.trainer)
        self.evaluator = GANEvaluator(self.model)

        self.training_data = torch.randn(16, 4)
        self.evaluation_data = torch.randn(8, 4)

    def test_evaluates_after_every_epoch_by_default(self):
        self.runner.fit(
            self.training_data,
            epochs=3,
            batch_size=4,
            evaluator=self.evaluator,
            evaluation_data=self.evaluation_data,
        )

        self.assertEqual(len(self.runner.evaluation_history), 3)
        self.assertEqual(
            [int(item["epoch"]) for item in self.runner.evaluation_history],
            [1, 2, 3],
        )

    def test_evaluation_interval_is_respected(self):
        self.runner.fit(
            self.training_data,
            epochs=5,
            batch_size=4,
            evaluator=self.evaluator,
            evaluation_data=self.evaluation_data,
            evaluation_interval=2,
        )

        self.assertEqual(
            [int(item["epoch"]) for item in self.runner.evaluation_history],
            [2, 4],
        )

    def test_evaluation_history_contains_all_metrics(self):
        self.runner.fit(
            self.training_data,
            epochs=1,
            batch_size=4,
            evaluator=self.evaluator,
            evaluation_data=self.evaluation_data,
        )

        expected = {
            "epoch",
            "real_score_mean",
            "fake_score_mean",
            "real_accuracy",
            "fake_accuracy",
            "discriminator_accuracy",
            "feature_mean_l2_distance",
            "feature_std_l2_distance",
            "real_feature_std_mean",
            "fake_feature_std_mean",
            "feature_diversity_ratio",
        }

        self.assertEqual(
            set(self.runner.evaluation_history[0]),
            expected,
        )

    def test_evaluation_can_be_exported_to_csv(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "reports" / "evaluation.csv"

            self.runner.fit(
                self.training_data,
                epochs=2,
                batch_size=4,
                evaluator=self.evaluator,
                evaluation_data=self.evaluation_data,
                evaluation_csv_path=csv_path,
            )

            self.assertTrue(csv_path.exists())

            with csv_path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as file:
                rows = list(csv.DictReader(file))

            self.assertEqual(len(rows), 2)
            self.assertEqual(
                [int(row["epoch"]) for row in rows],
                [1, 2],
            )

    def test_evaluation_is_disabled_by_default(self):
        self.runner.fit(
            self.training_data,
            epochs=2,
            batch_size=4,
        )

        self.assertEqual(self.runner.evaluation_history, [])

    def test_checkpoint_preserves_training_and_evaluation_history(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "gan.pt"

            self.runner.fit(
                self.training_data,
                epochs=2,
                batch_size=4,
                evaluator=self.evaluator,
                evaluation_data=self.evaluation_data,
                checkpoint_path=checkpoint_path,
            )

            restored_runner = GANTrainingRunner(
                GANTrainer(
                    self.model,
                    torch.optim.Adam(
                        self.model.generator.parameters(),
                        lr=0.001,
                    ),
                    torch.optim.Adam(
                        self.model.discriminator.parameters(),
                        lr=0.001,
                    ),
                )
            )

            GANCheckpointManager.load(
                restored_runner,
                checkpoint_path,
            )

            self.assertEqual(
                restored_runner.evaluation_history,
                self.runner.evaluation_history,
            )
            self.assertEqual(
                restored_runner.history,
                self.runner.history,
            )

    def test_evaluation_requires_evaluation_data(self):
        with self.assertRaises(TypeError):
            self.runner.fit(
                self.training_data,
                epochs=1,
                batch_size=4,
                evaluator=self.evaluator,
            )

    def test_evaluation_data_requires_evaluator(self):
        with self.assertRaises(ValueError):
            self.runner.fit(
                self.training_data,
                epochs=1,
                batch_size=4,
                evaluation_data=self.evaluation_data,
            )

    def test_rejects_invalid_evaluation_interval(self):
        with self.assertRaises(ValueError):
            self.runner.fit(
                self.training_data,
                epochs=2,
                batch_size=4,
                evaluator=self.evaluator,
                evaluation_data=self.evaluation_data,
                evaluation_interval=0,
            )



    def test_advanced_evaluation_exports_separate_csv(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "reports" / "advanced.csv"

            self.runner.fit(
                self.training_data,
                epochs=2,
                batch_size=4,
                evaluator=self.evaluator,
                evaluation_data=self.evaluation_data,
                advanced_evaluation_csv_path=csv_path,
            )

            self.assertTrue(csv_path.exists())

            with csv_path.open("r", newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            self.assertEqual(len(rows), 2)
            self.assertEqual([int(row["epoch"]) for row in rows], [1, 2])
            self.assertIn("frechet_feature_distance", rows[0])

    def test_advanced_evaluation_preserves_standard_history(self):
        self.runner.fit(
            self.training_data,
            epochs=1,
            batch_size=4,
            evaluator=self.evaluator,
            evaluation_data=self.evaluation_data,
            advanced_evaluation_csv_path="advanced.csv",
        )

        expected = {
            "epoch", "real_score_mean", "fake_score_mean",
            "real_accuracy", "fake_accuracy", "discriminator_accuracy",
            "feature_mean_l2_distance", "feature_std_l2_distance",
            "real_feature_std_mean", "fake_feature_std_mean",
            "feature_diversity_ratio",
        }

        self.assertEqual(set(self.runner.evaluation_history[0]), expected)
        self.assertEqual(
            set(self.runner.advanced_evaluation_history[0]),
            {"epoch", "frechet_feature_distance"},
        )

    def test_advanced_evaluation_requires_two_samples(self):
        with self.assertRaisesRegex(
            ValueError,
            "advanced evaluation requires at least two samples",
        ):
            self.runner.fit(
                self.training_data,
                epochs=1,
                batch_size=4,
                evaluator=self.evaluator,
                evaluation_data=self.evaluation_data[:1],
                advanced_evaluation_csv_path="advanced.csv",
            )

    def test_advanced_evaluation_requires_evaluator(self):
        with self.assertRaisesRegex(
            ValueError,
            "evaluator is required for advanced evaluation",
        ):
            self.runner.fit(
                self.training_data,
                epochs=1,
                batch_size=4,
                advanced_evaluation_csv_path="advanced.csv",
            )

    def test_advanced_evaluation_respects_evaluation_interval(self):
        self.runner.fit(
            self.training_data,
            epochs=5,
            batch_size=4,
            evaluator=self.evaluator,
            evaluation_data=self.evaluation_data,
            evaluation_interval=2,
            advanced_evaluation_csv_path="advanced.csv",
        )

        self.assertEqual(
            [int(item["epoch"]) for item in self.runner.advanced_evaluation_history],
            [2, 4],
        )
if __name__ == "__main__":
    unittest.main()
