import os
import tempfile
import unittest
from pathlib import Path

import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_checkpoint import GANCheckpointManager
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner


class TestGANCheckpointRandomStateDiscovery(unittest.TestCase):
    def setUp(self):
        model = GenerativeAdversarialNetwork(
            noise_dim=8,
            data_dim=4,
            hidden_dim=16,
        )
        trainer = GANTrainer(
            model,
            torch.optim.AdamW(model.generator.parameters(), lr=0.001),
            torch.optim.AdamW(model.discriminator.parameters(), lr=0.002),
        )
        self.runner = GANTrainingRunner(trainer)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_checkpoint(self, name):
        path = self.directory / name
        GANCheckpointManager.save(self.runner, path)
        return path

    def corrupt_random_states(self, path, value):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        checkpoint["random_states"] = value
        torch.save(checkpoint, path)

    def corrupt_advanced_history(self, path, value):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        checkpoint["advanced_evaluation_history"] = value
        torch.save(checkpoint, path)

    def test_skips_corrupt_newest_and_finds_previous_valid_checkpoint(self):
        older = self.make_checkpoint("older.pt")
        newer = self.make_checkpoint("newer.pt")

        self.corrupt_random_states(newer, {"broken": True})

        os.utime(older, (1000000000, 1000000000))
        os.utime(newer, (1000000001, 1000000001))

        self.assertEqual(GANCheckpointManager.find_latest(self.directory), older)

    def test_returns_none_when_only_checkpoint_has_corrupt_random_states(self):
        checkpoint = self.make_checkpoint("corrupt.pt")
        self.corrupt_random_states(checkpoint, {"broken": True})

        self.assertIsNone(GANCheckpointManager.find_latest(self.directory))

    def test_accepts_checkpoint_without_random_states(self):
        checkpoint = self.make_checkpoint("legacy.pt")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        saved.pop("random_states")
        torch.save(saved, checkpoint)

        self.assertEqual(GANCheckpointManager.find_latest(self.directory), checkpoint)

    def test_skips_checkpoint_with_corrupt_advanced_history(self):
        older = self.make_checkpoint("older.pt")
        newer = self.make_checkpoint("newer.pt")

        self.corrupt_advanced_history(
            newer,
            [{"epoch": 1, "frechet_feature_distance": -1.0}],
        )

        os.utime(older, (1000000000, 1000000000))
        os.utime(newer, (1000000001, 1000000001))

        self.assertEqual(
            GANCheckpointManager.find_latest(self.directory),
            older,
        )

    def test_accepts_legacy_checkpoint_without_advanced_history(self):
        checkpoint = self.make_checkpoint("legacy.pt")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        saved.pop("advanced_evaluation_history")
        torch.save(saved, checkpoint)

        self.assertEqual(
            GANCheckpointManager.find_latest(self.directory),
            checkpoint,
        )


if __name__ == "__main__":
    unittest.main()
