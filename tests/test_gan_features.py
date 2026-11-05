import unittest

import torch

from core.learning.gan import Discriminator


class TestDiscriminatorFeatures(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.discriminator = Discriminator(input_dim=4, hidden_dim=16)
        self.data = torch.randn(12, 4)

    def test_features_have_expected_shape(self):
        features = self.discriminator.forward_features(self.data)
        self.assertEqual(features.shape, (12, 16))

    def test_features_are_finite(self):
        features = self.discriminator.forward_features(self.data)
        self.assertTrue(torch.isfinite(features).all())

    def test_forward_returns_expected_shape(self):
        output = self.discriminator(self.data)
        self.assertEqual(output.shape, (12, 1))

    def test_forward_uses_extracted_features(self):
        features = self.discriminator.forward_features(self.data)
        expected = self.discriminator.network[4](features)
        actual = self.discriminator(self.data)
        self.assertTrue(torch.allclose(actual, expected))

    def test_rejects_wrong_input_shape(self):
        with self.assertRaises(ValueError):
            self.discriminator.forward_features(torch.randn(8, 5))


if __name__ == "__main__":
    unittest.main()
