import unittest

from core.learning.gan_config import GANExperimentConfig
from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.reproducibility import ReproducibilityManager
import torch


class TestGANConfigReproducibility(unittest.TestCase):

    def setUp(self):
        self.model = GenerativeAdversarialNetwork(
            noise_dim=8,
            data_dim=4,
            hidden_dim=16,
        )

        self.trainer = GANTrainer(
            self.model,
            torch.optim.AdamW(self.model.generator.parameters(), lr=0.001),
            torch.optim.AdamW(self.model.discriminator.parameters(), lr=0.002),
        )

    def tearDown(self):
        ReproducibilityManager.set_seed(42, deterministic=False)

    def test_capture_includes_seed(self):
        config = GANExperimentConfig.capture(
            self.trainer, "seeded", seed=123
        )
        self.assertEqual(config["reproducibility"]["seed"], 123)

    def test_capture_includes_deterministic_setting(self):
        config = GANExperimentConfig.capture(
            self.trainer, "deterministic", deterministic=True
        )
        self.assertTrue(config["reproducibility"]["deterministic"])

    def test_capture_uses_current_deterministic_setting(self):
        ReproducibilityManager.set_seed(42, deterministic=True)
        config = GANExperimentConfig.capture(self.trainer, "current")
        self.assertTrue(config["reproducibility"]["deterministic"])

    def test_capture_includes_runtime_metadata(self):
        config = GANExperimentConfig.capture(self.trainer, "runtime")
        runtime = config["reproducibility"]["runtime"]

        self.assertIn("python_version", runtime)
        self.assertIn("numpy_version", runtime)
        self.assertIn("pytorch_version", runtime)
        self.assertIn("device", runtime)
        self.assertIn("cuda_available", runtime)

    def test_seed_defaults_to_none(self):
        config = GANExperimentConfig.capture(self.trainer, "no-seed")
        self.assertIsNone(config["reproducibility"]["seed"])

    def test_rejects_boolean_seed(self):
        with self.assertRaises(TypeError):
            GANExperimentConfig.capture(self.trainer, "invalid", seed=True)

    def test_rejects_negative_seed(self):
        with self.assertRaises(ValueError):
            GANExperimentConfig.capture(self.trainer, "invalid", seed=-1)

    def test_rejects_invalid_deterministic_setting(self):
        with self.assertRaises(TypeError):
            GANExperimentConfig.capture(
                self.trainer, "invalid", deterministic=1
            )


if __name__ == "__main__":
    unittest.main()
