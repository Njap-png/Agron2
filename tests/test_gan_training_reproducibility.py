import unittest
import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner
from core.reproducibility import ReproducibilityManager


class TestGANTrainingReproducibility(unittest.TestCase):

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

        self.data = torch.arange(40, dtype=torch.float32).reshape(10, 4)

    def tearDown(self):
        ReproducibilityManager.set_seed(42, deterministic=False)

    def make_runner(self, captured_batches):
        runner = GANTrainingRunner(self.trainer)

        def fake_train_step(batch):
            captured_batches.append(batch.clone())
            return {
                "generator_loss": 1.0,
                "discriminator_loss": 2.0,
            }

        runner.trainer.train_step = fake_train_step
        return runner

    def test_seed_reproduces_batch_order(self):
        first_batches = []
        first = self.make_runner(first_batches)
        first.fit(self.data, epochs=1, batch_size=3, seed=123)

        second_batches = []
        second = self.make_runner(second_batches)
        second.fit(self.data, epochs=1, batch_size=3, seed=123)

        self.assertEqual(len(first_batches), len(second_batches))

        for first_batch, second_batch in zip(first_batches, second_batches):
            self.assertTrue(torch.equal(first_batch, second_batch))

    def test_seed_is_applied_before_training(self):
        runner = self.make_runner([])
        runner.fit(self.data, epochs=1, batch_size=5, seed=123)

        self.assertEqual(torch.initial_seed(), 123)

    def test_deterministic_mode_is_enabled(self):
        runner = self.make_runner([])
        runner.fit(
            self.data,
            epochs=1,
            batch_size=5,
            seed=123,
            deterministic=True,
        )

        self.assertTrue(torch.are_deterministic_algorithms_enabled())

    def test_deterministic_mode_can_be_disabled(self):
        ReproducibilityManager.set_seed(42, deterministic=True)

        runner = self.make_runner([])
        runner.fit(
            self.data,
            epochs=1,
            batch_size=5,
            seed=123,
            deterministic=False,
        )

        self.assertFalse(torch.are_deterministic_algorithms_enabled())

    def test_seed_defaults_to_none(self):
        runner = self.make_runner([])
        history = runner.fit(self.data, epochs=1, batch_size=5)

        self.assertEqual(len(history), 1)

    def test_rejects_boolean_seed(self):
        runner = self.make_runner([])

        with self.assertRaises(TypeError):
            runner.fit(self.data, epochs=1, batch_size=5, seed=True)

    def test_rejects_negative_seed(self):
        runner = self.make_runner([])

        with self.assertRaises(ValueError):
            runner.fit(self.data, epochs=1, batch_size=5, seed=-1)

    def test_rejects_deterministic_without_seed(self):
        runner = self.make_runner([])

        with self.assertRaises(ValueError):
            runner.fit(
                self.data,
                epochs=1,
                batch_size=5,
                deterministic=True,
            )

    def test_progress_reports_cumulative_total_epochs(self):
        runner = self.make_runner([])
        runner.history.append({
            "epoch": 1.0,
            "generator_loss": 1.0,
            "discriminator_loss": 2.0,
            "steps": 2.0,
            "samples": 10.0,
        })

        progress = []
        runner.fit(
            self.data,
            epochs=2,
            batch_size=5,
            shuffle=False,
            progress_callback=progress.append,
        )

        self.assertTrue(progress)
        self.assertEqual(progress[0]["epoch"], 2.0)
        self.assertEqual(progress[0]["total_epochs"], 3.0)


if __name__ == "__main__":
    unittest.main()
