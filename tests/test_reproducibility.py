import random
import unittest

import numpy as np
import torch

from core.reproducibility import ReproducibilityManager


class TestReproducibilityManager(unittest.TestCase):

    def tearDown(self):
        ReproducibilityManager.set_seed(42, deterministic=False)

    def test_sets_all_random_seeds(self):
        result = ReproducibilityManager.set_seed(123)

        self.assertEqual(result["seed"], 123)
        self.assertEqual(random.random(), random.Random(123).random())

        np.random.seed(123)
        expected_numpy = np.random.random()

        ReproducibilityManager.set_seed(123)
        self.assertEqual(np.random.random(), expected_numpy)

    def test_torch_random_values_repeat(self):
        ReproducibilityManager.set_seed(456)
        first = torch.rand(5)

        ReproducibilityManager.set_seed(456)
        second = torch.rand(5)

        self.assertTrue(torch.equal(first, second))

    def test_numpy_random_values_repeat(self):
        ReproducibilityManager.set_seed(789)
        first = np.random.random(5)

        ReproducibilityManager.set_seed(789)
        second = np.random.random(5)

        np.testing.assert_array_equal(first, second)

    def test_python_random_values_repeat(self):
        ReproducibilityManager.set_seed(321)
        first = [random.random() for _ in range(5)]

        ReproducibilityManager.set_seed(321)
        second = [random.random() for _ in range(5)]

        self.assertEqual(first, second)

    def test_deterministic_mode_enabled(self):
        result = ReproducibilityManager.set_seed(42, deterministic=True)

        self.assertTrue(result["deterministic"])
        self.assertTrue(torch.are_deterministic_algorithms_enabled())

    def test_deterministic_mode_disabled(self):
        ReproducibilityManager.set_seed(42, deterministic=True)
        result = ReproducibilityManager.set_seed(42, deterministic=False)

        self.assertFalse(result["deterministic"])
        self.assertFalse(torch.are_deterministic_algorithms_enabled())

    def test_rejects_boolean_seed(self):
        with self.assertRaises(TypeError):
            ReproducibilityManager.set_seed(True)

    def test_rejects_non_integer_seed(self):
        with self.assertRaises(TypeError):
            ReproducibilityManager.set_seed(1.5)

    def test_rejects_negative_seed(self):
        with self.assertRaises(ValueError):
            ReproducibilityManager.set_seed(-1)

    def test_rejects_invalid_deterministic_setting(self):
        with self.assertRaises(TypeError):
            ReproducibilityManager.set_seed(42, deterministic=1)

    def test_runtime_information(self):
        info = ReproducibilityManager.runtime_info()

        self.assertIn("python_version", info)
        self.assertIn("pytorch_version", info)
        self.assertIn("numpy_version", info)
        self.assertIn("device", info)
        self.assertIn(info["device"], ("cpu", "cuda"))
        self.assertIsInstance(info["cuda_available"], bool)


if __name__ == "__main__":
    unittest.main()
