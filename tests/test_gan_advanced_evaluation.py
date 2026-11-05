import unittest

import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_evaluation import GANEvaluator


class TestAdvancedGANEvaluation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = GenerativeAdversarialNetwork(
            noise_dim=8,
            data_dim=4,
            hidden_dim=16,
        )
        self.evaluator = GANEvaluator(self.model)
        self.real = torch.randn(32, 4)
        self.fake = torch.randn(32, 4)

    def test_advanced_evaluation_returns_original_metrics(self):
        metrics = self.evaluator.evaluate_with_frechet(
            self.real,
            self.fake,
        )
        self.assertEqual(
            set(metrics) - {"frechet_feature_distance"},
            set(self.evaluator.evaluate(self.real, self.fake)),
        )

    def test_advanced_evaluation_returns_frechet_metric(self):
        metrics = self.evaluator.evaluate_with_frechet(
            self.real,
            self.fake,
        )
        self.assertIn("frechet_feature_distance", metrics)

    def test_frechet_metric_is_finite_and_nonnegative(self):
        metrics = self.evaluator.evaluate_with_frechet(
            self.real,
            self.fake,
        )
        value = metrics["frechet_feature_distance"]
        self.assertTrue(torch.isfinite(torch.tensor(value)))
        self.assertGreaterEqual(value, 0.0)

    def test_original_evaluate_schema_is_unchanged(self):
        metrics = self.evaluator.evaluate(self.real, self.fake)
        self.assertEqual(len(metrics), 10)
        self.assertNotIn("frechet_feature_distance", metrics)

    def test_advanced_evaluation_preserves_model_modes(self):
        self.model.generator.train()
        self.model.discriminator.eval()

        self.evaluator.evaluate_with_frechet(self.real, self.fake)

        self.assertTrue(self.model.generator.training)
        self.assertFalse(self.model.discriminator.training)

    def test_advanced_evaluation_requires_two_real_samples(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate_with_frechet(self.real[:1], self.fake)

    def test_advanced_evaluation_requires_two_fake_samples(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate_with_frechet(self.real, self.fake[:1])

    def test_advanced_evaluation_can_generate_fake_samples(self):
        metrics = self.evaluator.evaluate_with_frechet(self.real)
        self.assertIn("frechet_feature_distance", metrics)


if __name__ == "__main__":
    unittest.main()
