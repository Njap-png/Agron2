import copy
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training.checkpoint_manager import SFTCheckpointManager
from training.sampler import StatefulRandomBatchSampler


class TestSFTCheckpointManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.directory = Path(self.temp_dir.name)
        self.checkpoint_path = self.directory / "step_000010.pt"

        self.model = nn.Linear(4, 2)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=0.001,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=10,
        )
        self.sampler = StatefulRandomBatchSampler(
            dataset_size=20,
            batch_size=4,
            seed=42,
        )

        self.identity = {
            "initialization_sha256": "a" * 64,
            "tokenizer_sha256": "b" * 64,
            "dataset_manifest_sha256": "c" * 64,
            "model_config_sha256": "d" * 64,
            "experiment_config_sha256": "e" * 64,
        }

        self.progress = {
            "optimizer_step": 10,
            "epoch": 2,
            "supervised_tokens": 5000,
            "examples_seen": 100,
        }

    def test_manager_exposes_expected_interface(self):
        for method in ("save", "load", "find_latest", "load_latest"):
            self.assertTrue(
                callable(getattr(SFTCheckpointManager, method, None)),
                f"Missing manager method: {method}",
            )

    def test_checkpoint_identity_is_stable(self):
        first = SFTCheckpointManager.identity_fingerprint(
            self.identity
        )
        second = SFTCheckpointManager.identity_fingerprint(
            dict(reversed(list(self.identity.items())))
        )

        self.assertEqual(first, second)

    def test_checkpoint_identity_changes_when_input_changes(self):
        first = SFTCheckpointManager.identity_fingerprint(
            self.identity
        )

        changed = dict(self.identity)
        changed["tokenizer_sha256"] = "f" * 64

        second = SFTCheckpointManager.identity_fingerprint(changed)

        self.assertNotEqual(first, second)

    def test_identity_fingerprint_rejects_non_dictionary(self):
        with self.assertRaises(TypeError):
            SFTCheckpointManager.identity_fingerprint([])

    def test_identity_fingerprint_rejects_empty_dictionary(self):
        with self.assertRaises(ValueError):
            SFTCheckpointManager.identity_fingerprint({})

    def test_identity_fingerprint_rejects_non_string_keys(self):
        with self.assertRaises(TypeError):
            SFTCheckpointManager.identity_fingerprint({1: "invalid"})

    def test_save_and_load_restores_model_and_progress(self):
        original_weights = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
        }

        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(1.0)

        loaded_progress = SFTCheckpointManager.load(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            expected_identity=self.identity,
        )

        for name, parameter in self.model.named_parameters():
            self.assertTrue(
                torch.equal(parameter, original_weights[name]),
                f"Model parameter was not restored: {name}",
            )

        self.assertEqual(loaded_progress, self.progress)

    def test_saved_checkpoint_supports_weights_only_loading(self):
        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        self.assertIsInstance(checkpoint, dict)
        self.assertIn("model_state", checkpoint)
        self.assertIn("optimizer_state", checkpoint)
        self.assertIn("scheduler_state", checkpoint)
        self.assertIn("sampler_state", checkpoint)
        self.assertIn("progress", checkpoint)
        self.assertIn("identity", checkpoint)

    def test_save_and_load_restores_exact_next_sampler_batch(self):
        expected_sampler = StatefulRandomBatchSampler(
            dataset_size=20,
            batch_size=4,
            seed=42,
        )

        consumed = next(iter(expected_sampler))
        self.assertEqual(len(consumed), 4)

        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=expected_sampler,
            progress=self.progress,
            identity=self.identity,
        )

        expected_next_batch = next(iter(expected_sampler))

        SFTCheckpointManager.load(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            expected_identity=self.identity,
        )

        actual_next_batch = next(iter(self.sampler))

        self.assertEqual(actual_next_batch, expected_next_batch)

    def test_save_and_load_restores_optimizer_state(self):
        inputs = torch.randn(4, 4)
        targets = torch.randn(4, 2)

        loss = nn.functional.mse_loss(self.model(inputs), targets)
        loss.backward()
        self.optimizer.step()

        expected_state = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in self.optimizer.state_dict()["state"][0].items()
        }

        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

        self.optimizer.state.clear()

        SFTCheckpointManager.load(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            expected_identity=self.identity,
        )

        restored_state = self.optimizer.state_dict()["state"][0]

        for key, expected in expected_state.items():
            actual = restored_state[key]
            if isinstance(expected, torch.Tensor):
                self.assertTrue(torch.equal(actual, expected))
            else:
                self.assertEqual(actual, expected)

    def test_save_and_load_restores_scheduler_state(self):
        self.optimizer.zero_grad()
        loss = self.model(torch.randn(2, 4)).sum()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        expected_state = self.scheduler.state_dict().copy()

        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

        self.scheduler.step()

        SFTCheckpointManager.load(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            expected_identity=self.identity,
        )

        restored_state = self.scheduler.state_dict()

        self.assertEqual(
            restored_state["last_epoch"],
            expected_state["last_epoch"],
        )
        self.assertEqual(
            restored_state["_last_lr"],
            expected_state["_last_lr"],
        )

    def test_load_latest_restores_newest_checkpoint(self):
        checkpoint_dir = self.directory / "recovery"
        checkpoint_dir.mkdir()

        older_path = checkpoint_dir / "step_000010.pt"
        newer_path = checkpoint_dir / "step_000020.pt"

        SFTCheckpointManager.save(
            path=older_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress={**self.progress, "optimizer_step": 10},
            identity=self.identity,
        )

        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(5.0)

        expected_weights = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
        }

        SFTCheckpointManager.save(
            path=newer_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress={**self.progress, "optimizer_step": 20},
            identity=self.identity,
        )

        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()

        loaded_progress = SFTCheckpointManager.load_latest(
            directory=checkpoint_dir,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            expected_identity=self.identity,
        )

        self.assertEqual(loaded_progress["optimizer_step"], 20)

        for name, parameter in self.model.named_parameters():
            self.assertTrue(
                torch.equal(parameter, expected_weights[name]),
                f"Latest checkpoint did not restore parameter: {name}",
            )

    def test_find_latest_ignores_corrupt_and_temporary_files(self):
        checkpoint_dir = self.directory / "checkpoints"
        checkpoint_dir.mkdir()

        older_path = checkpoint_dir / "step_000010.pt"
        newer_path = checkpoint_dir / "step_000020.pt"

        SFTCheckpointManager.save(
            path=older_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress={**self.progress, "optimizer_step": 10},
            identity=self.identity,
        )

        SFTCheckpointManager.save(
            path=newer_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress={**self.progress, "optimizer_step": 20},
            identity=self.identity,
        )

        (checkpoint_dir / "step_000030.pt").write_bytes(b"corrupt")
        (checkpoint_dir / "step_000040.pt.tmp").write_bytes(b"incomplete")

        latest = SFTCheckpointManager.find_latest(
            directory=checkpoint_dir,
            expected_identity=self.identity,
        )

        self.assertEqual(latest, newer_path)

    def test_progress_rejection_does_not_mutate_live_training_state(self):
        import copy

        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

        inputs = torch.randn(4, 4)
        targets = torch.randn(4, 2)
        loss = nn.functional.mse_loss(self.model(inputs), targets)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()
        next(iter(self.sampler))

        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(3.0)

        random.random()
        np.random.random()
        torch.rand(5)

        expected_model = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }
        expected_optimizer = copy.deepcopy(self.optimizer.state_dict())
        expected_scheduler = copy.deepcopy(self.scheduler.state_dict())
        expected_sampler = copy.deepcopy(self.sampler.state_dict())
        expected_python_rng = random.getstate()
        expected_numpy_rng = np.random.get_state()
        expected_torch_rng = torch.get_rng_state().clone()

        def assert_nested_equal(expected, actual):
            if isinstance(expected, torch.Tensor):
                self.assertTrue(torch.equal(expected, actual))
            elif isinstance(expected, np.ndarray):
                np.testing.assert_array_equal(expected, actual)
            elif isinstance(expected, dict):
                self.assertEqual(set(expected), set(actual))
                for key in expected:
                    assert_nested_equal(expected[key], actual[key])
            elif isinstance(expected, (tuple, list)):
                self.assertEqual(len(expected), len(actual))
                for expected_item, actual_item in zip(expected, actual):
                    assert_nested_equal(expected_item, actual_item)
            else:
                self.assertEqual(expected, actual)

        def reject_progress(progress, sampler_state):
            self.assertEqual(progress, self.progress)
            self.assertIsInstance(sampler_state, dict)
            raise ValueError("Rejected trainer progress.")

        with self.assertRaisesRegex(ValueError, "Rejected trainer progress"):
            SFTCheckpointManager.load(
                path=self.checkpoint_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                sampler=self.sampler,
                expected_identity=self.identity,
                progress_validator=reject_progress,
            )

        for name, value in self.model.state_dict().items():
            self.assertTrue(
                torch.equal(value, expected_model[name]),
                f"Model state changed after progress rejection: {name}",
            )

        assert_nested_equal(
            expected_optimizer,
            self.optimizer.state_dict(),
        )
        assert_nested_equal(
            expected_scheduler,
            self.scheduler.state_dict(),
        )
        assert_nested_equal(
            expected_sampler,
            self.sampler.state_dict(),
        )
        assert_nested_equal(expected_python_rng, random.getstate())
        assert_nested_equal(expected_numpy_rng, np.random.get_state())
        assert_nested_equal(expected_torch_rng, torch.get_rng_state())

    def test_failed_restore_rolls_back_model_changes(self):
        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(2.0)

        expected_weights = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
        }

        original_load = self.sampler.load_state_dict
        calls = {"count": 0}

        def fail_once(state):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("Simulated sampler restoration failure.")
            return original_load(state)

        self.sampler.load_state_dict = fail_once

        try:
            with self.assertRaises(RuntimeError):
                SFTCheckpointManager.load(
                    path=self.checkpoint_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    sampler=self.sampler,
                    expected_identity=self.identity,
                )
        finally:
            self.sampler.load_state_dict = original_load

        for name, parameter in self.model.named_parameters():
            self.assertTrue(
                torch.equal(parameter, expected_weights[name]),
                f"Model was not rolled back after restore failure: {name}",
            )

        self.assertGreaterEqual(calls["count"], 2)

    def test_load_rejects_corrupted_checkpoint(self):
        self.checkpoint_path.write_bytes(b"not a valid PyTorch checkpoint")

        original_weights = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
        }

        with self.assertRaises((ValueError, RuntimeError, OSError, EOFError)):
            SFTCheckpointManager.load(
                path=self.checkpoint_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                sampler=self.sampler,
                expected_identity=self.identity,
            )

        for name, parameter in self.model.named_parameters():
            self.assertTrue(
                torch.equal(parameter, original_weights[name]),
                f"Model changed after corrupted checkpoint rejection: {name}",
            )

    def test_load_rejects_mismatched_experiment_identity(self):
        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

        changed_identity = dict(self.identity)
        changed_identity["tokenizer_sha256"] = "f" * 64

        original_weights = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
        }

        with self.assertRaises(ValueError):
            SFTCheckpointManager.load(
                path=self.checkpoint_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                sampler=self.sampler,
                expected_identity=changed_identity,
            )

        for name, parameter in self.model.named_parameters():
            self.assertTrue(
                torch.equal(parameter, original_weights[name]),
                f"Model changed after identity rejection: {name}",
            )

    def test_checkpoint_contains_all_random_states(self):
        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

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

    def test_restores_python_numpy_and_torch_random_sequences(self):
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)

        SFTCheckpointManager.save(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

        expected_python = random.random()
        expected_numpy = np.random.random()
        expected_torch = torch.rand(5)

        random.seed(9999)
        np.random.seed(9999)
        torch.manual_seed(9999)

        SFTCheckpointManager.load(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            expected_identity=self.identity,
        )

        actual_python = random.random()
        actual_numpy = np.random.random()
        actual_torch = torch.rand(5)

        self.assertEqual(actual_python, expected_python)
        self.assertEqual(actual_numpy, expected_numpy)
        self.assertTrue(torch.equal(actual_torch, expected_torch))

if __name__ == "__main__":
    unittest.main()
