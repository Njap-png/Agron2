import json
import tempfile
import unittest
from pathlib import Path

import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_config import GANExperimentConfig


class TestGANExperimentConfig(unittest.TestCase):

    def setUp(self):
        self.model = GenerativeAdversarialNetwork(
            noise_dim=8,
            data_dim=4,
            hidden_dim=16,
        )

        self.trainer = GANTrainer(
            self.model,
            torch.optim.AdamW(
                self.model.generator.parameters(),
                lr=0.001,
                weight_decay=0.01,
            ),
            torch.optim.AdamW(
                self.model.discriminator.parameters(),
                lr=0.002,
                weight_decay=0.02,
            ),
        )

        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_capture_model_configuration(self):
        config = GANExperimentConfig.capture(self.trainer, "test")

        self.assertEqual(config["model"]["noise_dim"], 8)
        self.assertEqual(config["model"]["data_dim"], 4)
        self.assertEqual(config["model"]["hidden_dim"], 16)

    def test_capture_optimizer_configuration(self):
        config = GANExperimentConfig.capture(self.trainer, "test")

        self.assertEqual(
            config["optimizers"]["generator"]["type"],
            "AdamW",
        )
        self.assertEqual(
            config["optimizers"]["generator"]["parameter_groups"][0]["lr"],
            0.001,
        )
        self.assertEqual(
            config["optimizers"]["discriminator"]["parameter_groups"][0]["lr"],
            0.002,
        )

    def test_capture_experiment_details(self):
        config = GANExperimentConfig.capture(
            self.trainer,
            "experiment-a",
            description="First GAN experiment",
            batch_size=32,
            epochs=10,
        )

        self.assertEqual(config["experiment"]["name"], "experiment-a")
        self.assertEqual(config["experiment"]["description"], "First GAN experiment")
        self.assertEqual(config["training"]["batch_size"], 32)
        self.assertEqual(config["training"]["epochs"], 10)
        self.assertIn("created_at", config["experiment"])

    def test_save_and_load_configuration(self):
        config = GANExperimentConfig.capture(self.trainer, "test")
        path = self.directory / "experiment.json"

        GANExperimentConfig.save(config, path)
        loaded = GANExperimentConfig.load(path)

        self.assertEqual(loaded, config)

    def test_save_creates_parent_directories(self):
        config = GANExperimentConfig.capture(self.trainer, "test")
        path = self.directory / "nested" / "experiment.json"

        GANExperimentConfig.save(config, path)

        self.assertTrue(path.is_file())

    def test_rejects_invalid_trainer(self):
        with self.assertRaises(TypeError):
            GANExperimentConfig.capture(None, "test")

    def test_rejects_empty_name(self):
        with self.assertRaises(ValueError):
            GANExperimentConfig.capture(self.trainer, " ")

    def test_rejects_invalid_description(self):
        with self.assertRaises(TypeError):
            GANExperimentConfig.capture(self.trainer, "test", description=123)

    def test_rejects_invalid_training_settings(self):
        with self.assertRaises(ValueError):
            GANExperimentConfig.capture(
                self.trainer, "test", batch_size=0
            )

        with self.assertRaises(ValueError):
            GANExperimentConfig.capture(
                self.trainer, "test", epochs=True
            )

    def test_rejects_invalid_save_path(self):
        config = GANExperimentConfig.capture(self.trainer, "test")

        with self.assertRaises(TypeError):
            GANExperimentConfig.save(config, 123)

        with self.assertRaises(ValueError):
            GANExperimentConfig.save(config, self.directory / "config.txt")

    def test_rejects_missing_configuration(self):
        with self.assertRaises(FileNotFoundError):
            GANExperimentConfig.load(self.directory / "missing.json")

    def test_rejects_unsupported_format_version(self):
        path = self.directory / "invalid.json"
        path.write_text(
            json.dumps({
                "format_version": 999,
                "experiment": {},
                "model": {},
                "training": {},
                "optimizers": {},
            }),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            GANExperimentConfig.load(path)

    def test_rejects_incomplete_configuration(self):
        path = self.directory / "incomplete.json"
        path.write_text(
            json.dumps({"format_version": 1}),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            GANExperimentConfig.load(path)


if __name__ == "__main__":
    unittest.main()
