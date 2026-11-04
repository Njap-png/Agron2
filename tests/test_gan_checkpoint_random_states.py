import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_checkpoint import GANCheckpointManager
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner
from core.reproducibility import ReproducibilityManager


class TestGANCheckpointRandomStates(unittest.TestCase):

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
        self.checkpoint_path = Path(self.temp_dir.name) / "random_state.pt"

    def tearDown(self):
        self.temp_dir.cleanup()
        ReproducibilityManager.set_seed(42, deterministic=False)

    def test_restores_python_numpy_and_torch_random_sequences(self):
        ReproducibilityManager.set_seed(1234)

        GANCheckpointManager.save(self.runner, self.checkpoint_path)

        expected_python = random.random()
        expected_numpy = np.random.random()
        expected_torch = torch.rand(5)

        ReproducibilityManager.set_seed(9999)

        GANCheckpointManager.load(self.runner, self.checkpoint_path)

        actual_python = random.random()
        actual_numpy = np.random.random()
        actual_torch = torch.rand(5)

        self.assertEqual(actual_python, expected_python)
        self.assertEqual(actual_numpy, expected_numpy)
        self.assertTrue(torch.equal(actual_torch, expected_torch))

    def test_checkpoint_contains_random_states(self):
        GANCheckpointManager.save(self.runner, self.checkpoint_path)

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        self.assertIn("random_states", checkpoint)

        states = checkpoint["random_states"]
        self.assertIn("python", states)
        self.assertIn("numpy", states)
        self.assertIn("torch_cpu", states)
        self.assertIn("torch_cuda", states)

    def test_old_checkpoint_without_random_states_still_loads(self):
        GANCheckpointManager.save(self.runner, self.checkpoint_path)

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        checkpoint.pop("random_states")
        torch.save(checkpoint, self.checkpoint_path)

        loaded_path = GANCheckpointManager.load(
            self.runner,
            self.checkpoint_path,
        )

        self.assertEqual(loaded_path, self.checkpoint_path)

    def test_restores_cuda_random_states_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        ReproducibilityManager.set_seed(5678)

        GANCheckpointManager.save(self.runner, self.checkpoint_path)

        expected = torch.rand(5, device="cuda")

        torch.manual_seed(9999)
        torch.cuda.manual_seed_all(9999)

        GANCheckpointManager.load(self.runner, self.checkpoint_path)

        actual = torch.rand(5, device="cuda")

        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
