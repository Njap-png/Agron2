import unittest

import torch

from core.learning.gan_evaluation import GANEvaluator


class TestFrechetFeatureDistance(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.real = torch.randn(64, 8)
        self.fake = torch.randn(64, 8)

    def test_identical_features_have_zero_distance(self):
        distance = GANEvaluator.frechet_feature_distance(
            self.real,
            self.real.clone(),
        )
        self.assertAlmostEqual(distance, 0.0, places=5)

    def test_different_means_produce_positive_distance(self):
        shifted = self.fake + 3.0
        distance = GANEvaluator.frechet_feature_distance(
            self.real,
            shifted,
        )
        self.assertGreater(distance, 0.0)

    def test_different_covariances_produce_positive_distance(self):
        scaled = self.real * 2.0
        distance = GANEvaluator.frechet_feature_distance(
            self.real,
            scaled,
        )
        self.assertGreater(distance, 0.0)

    def test_distance_is_finite(self):
        distance = GANEvaluator.frechet_feature_distance(
            self.real,
            self.fake,
        )
        self.assertTrue(torch.isfinite(torch.tensor(distance)))

    def test_distance_is_nonnegative(self):
        distance = GANEvaluator.frechet_feature_distance(
            self.real,
            self.fake,
        )
        self.assertGreaterEqual(distance, 0.0)

    def test_distance_is_symmetric(self):
        forward = GANEvaluator.frechet_feature_distance(
            self.real,
            self.fake,
        )
        backward = GANEvaluator.frechet_feature_distance(
            self.fake,
            self.real,
        )
        self.assertAlmostEqual(forward, backward, places=4)

    def test_supports_float16_features_on_cpu(self):
        real = self.real.to(torch.float16)
        fake = self.fake.to(torch.float16)

        distance = GANEvaluator.frechet_feature_distance(real, fake)

        self.assertTrue(torch.isfinite(torch.tensor(distance)))
        self.assertGreaterEqual(distance, 0.0)

    def test_supports_bfloat16_features_on_cpu(self):
        real = self.real.to(torch.bfloat16)
        fake = self.fake.to(torch.bfloat16)

        distance = GANEvaluator.frechet_feature_distance(real, fake)

        self.assertTrue(torch.isfinite(torch.tensor(distance)))
        self.assertGreaterEqual(distance, 0.0)

    def test_low_precision_identical_features_have_zero_distance(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                features = self.real.to(dtype)

                distance = GANEvaluator.frechet_feature_distance(
                    features,
                    features.clone(),
                )

                self.assertAlmostEqual(distance, 0.0, places=5)

    def test_float64_preserves_high_precision_computation(self):
        real = self.real.to(torch.float64)
        fake = self.fake.to(torch.float64)

        distance = GANEvaluator.frechet_feature_distance(real, fake)

        self.assertTrue(torch.isfinite(torch.tensor(distance)))
        self.assertGreaterEqual(distance, 0.0)

    def test_rejects_single_sample(self):
        with self.assertRaises(ValueError):
            GANEvaluator.frechet_feature_distance(
                self.real[:1],
                self.fake[:1],
            )

    def test_rejects_different_feature_dimensions(self):
        with self.assertRaises(ValueError):
            GANEvaluator.frechet_feature_distance(
                self.real,
                torch.randn(64, 5),
            )

    def test_rejects_nonfinite_features(self):
        invalid = self.fake.clone()
        invalid[0, 0] = float("nan")

        with self.assertRaises(ValueError):
            GANEvaluator.frechet_feature_distance(
                self.real,
                invalid,
            )


if __name__ == "__main__":
    unittest.main()
