import unittest

import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_evaluation import GANEvaluator


class TestGANEvaluator(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

        self.model = GenerativeAdversarialNetwork(
            noise_dim=8,
            data_dim=4,
            hidden_dim=16,
        )

        self.evaluator = GANEvaluator(self.model)

        self.real_data = torch.randn(32, 4)
        self.fake_data = torch.randn(32, 4)

    def test_evaluator_requires_gan_model(self):
        with self.assertRaises(TypeError):
            GANEvaluator(torch.nn.Linear(4, 4))

    def test_evaluate_returns_all_metrics(self):
        metrics = self.evaluator.evaluate(
            self.real_data,
            self.fake_data,
        )

        expected = {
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

        self.assertEqual(set(metrics), expected)

    def test_all_metrics_are_finite_numbers(self):
        metrics = self.evaluator.evaluate(
            self.real_data,
            self.fake_data,
        )

        for value in metrics.values():
            self.assertIsInstance(value, float)
            self.assertTrue(torch.isfinite(torch.tensor(value)))

    def test_accuracy_values_are_between_zero_and_one(self):
        metrics = self.evaluator.evaluate(
            self.real_data,
            self.fake_data,
        )

        for name in (
            "real_accuracy",
            "fake_accuracy",
            "discriminator_accuracy",
        ):
            self.assertGreaterEqual(metrics[name], 0.0)
            self.assertLessEqual(metrics[name], 1.0)

    def test_feature_distances_are_nonnegative(self):
        metrics = self.evaluator.evaluate(
            self.real_data,
            self.fake_data,
        )

        self.assertGreaterEqual(metrics["feature_mean_l2_distance"], 0.0)
        self.assertGreaterEqual(metrics["feature_std_l2_distance"], 0.0)

    def test_identical_data_has_zero_feature_distances(self):
        metrics = self.evaluator.evaluate(
            self.real_data,
            self.real_data.clone(),
        )

        self.assertAlmostEqual(
            metrics["feature_mean_l2_distance"],
            0.0,
            places=6,
        )
        self.assertAlmostEqual(
            metrics["feature_std_l2_distance"],
            0.0,
            places=6,
        )
        self.assertAlmostEqual(
            metrics["feature_diversity_ratio"],
            1.0,
            places=6,
        )

    def test_generates_fake_data_when_not_supplied(self):
        metrics = self.evaluator.evaluate(self.real_data)

        self.assertIn("fake_score_mean", metrics)
        self.assertTrue(torch.isfinite(
            torch.tensor(metrics["fake_score_mean"])
        ))

    def test_evaluation_does_not_change_model_weights(self):
        before = {
            name: parameter.detach().clone()
            for name, parameter in self.model.state_dict().items()
        }

        self.evaluator.evaluate(self.real_data, self.fake_data)

        after = self.model.state_dict()

        for name in before:
            self.assertTrue(torch.equal(before[name], after[name]))

    def test_evaluation_restores_training_modes(self):
        self.model.generator.train()
        self.model.discriminator.train()

        self.evaluator.evaluate(self.real_data, self.fake_data)

        self.assertTrue(self.model.generator.training)
        self.assertTrue(self.model.discriminator.training)

    def test_evaluation_restores_evaluation_modes(self):
        self.model.generator.eval()
        self.model.discriminator.eval()

        self.evaluator.evaluate(self.real_data, self.fake_data)

        self.assertFalse(self.model.generator.training)
        self.assertFalse(self.model.discriminator.training)

    def test_rejects_non_tensor_real_data(self):
        with self.assertRaises(TypeError):
            self.evaluator.evaluate([1, 2, 3])

    def test_rejects_wrong_real_data_shape(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(torch.randn(8, 5))

    def test_rejects_empty_real_data(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(torch.empty(0, 4))

    def test_rejects_integer_real_data(self):
        with self.assertRaises(TypeError):
            self.evaluator.evaluate(torch.ones(8, 4, dtype=torch.int64))

    def test_rejects_nonfinite_real_data(self):
        invalid = self.real_data.clone()
        invalid[0, 0] = float("nan")

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(invalid)

    def test_rejects_wrong_fake_data_shape(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                self.real_data,
                torch.randn(8, 5),
            )

    def test_rejects_empty_fake_data(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                self.real_data,
                torch.empty(0, 4),
            )

    def test_rejects_nonfinite_fake_data(self):
        invalid = self.fake_data.clone()
        invalid[0, 0] = float("inf")

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(self.real_data, invalid)


if __name__ == "__main__":
    unittest.main()
