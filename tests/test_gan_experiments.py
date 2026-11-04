import csv
import tempfile
import unittest
from pathlib import Path

from core.learning.gan_experiments import GANExperimentComparator


class TestGANExperimentComparator(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_csv(self, filename, rows):
        path = self.directory / filename

        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "epoch", "generator_loss", "discriminator_loss",
                    "steps", "samples"
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        return path

    def test_compare_two_experiments(self):
        first = self.create_csv("first.csv", [
            {"epoch": 1, "generator_loss": 2.0, "discriminator_loss": 1.5,
             "steps": 3, "samples": 10},
            {"epoch": 2, "generator_loss": 1.2, "discriminator_loss": 1.1,
             "steps": 6, "samples": 10},
        ])

        second = self.create_csv("second.csv", [
            {"epoch": 1, "generator_loss": 1.8, "discriminator_loss": 1.4,
             "steps": 3, "samples": 8},
            {"epoch": 2, "generator_loss": 1.0, "discriminator_loss": 0.9,
             "steps": 6, "samples": 8},
        ])

        results = GANExperimentComparator.compare({
            "first": first,
            "second": second,
        })

        self.assertEqual(results["first"]["completed_epochs"], 2)
        self.assertEqual(results["first"]["total_steps"], 6)
        self.assertEqual(results["first"]["total_samples"], 20)
        self.assertEqual(results["first"]["best_generator_loss"], 1.2)
        self.assertEqual(results["second"]["final_discriminator_loss"], 0.9)

    def test_rankings(self):
        results = {
            "first": {
                "final_generator_loss": 1.2,
                "final_discriminator_loss": 1.1,
            },
            "second": {
                "final_generator_loss": 1.0,
                "final_discriminator_loss": 0.9,
            },
        }

        rankings = GANExperimentComparator.rankings(results)

        self.assertEqual(rankings["generator_loss"], ["second", "first"])
        self.assertEqual(rankings["discriminator_loss"], ["second", "first"])

    def test_rejects_fewer_than_two_experiments(self):
        with self.assertRaises(ValueError):
            GANExperimentComparator.compare({"one": "one.csv"})

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            GANExperimentComparator.compare([])

    def test_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            GANExperimentComparator.compare({
                "first": self.directory / "missing1.csv",
                "second": self.directory / "missing2.csv",
            })

    def test_rejects_missing_columns(self):
        first = self.directory / "first.csv"
        first.write_text("epoch,generator_loss\n1,1.0\n", encoding="utf-8")
        second = self.create_csv("second.csv", [
            {"epoch": 1, "generator_loss": 1.0, "discriminator_loss": 1.0,
             "steps": 1, "samples": 1},
        ])

        with self.assertRaises(ValueError):
            GANExperimentComparator.compare({
                "first": first, "second": second
            })

    def test_rejects_empty_history(self):
        first = self.create_csv("first.csv", [])
        second = self.create_csv("second.csv", [
            {"epoch": 1, "generator_loss": 1.0, "discriminator_loss": 1.0,
             "steps": 1, "samples": 1},
        ])

        with self.assertRaises(ValueError):
            GANExperimentComparator.compare({
                "first": first, "second": second
            })

    def test_rejects_non_finite_values(self):
        first = self.create_csv("first.csv", [
            {"epoch": 1, "generator_loss": "nan", "discriminator_loss": 1.0,
             "steps": 1, "samples": 1},
        ])
        second = self.create_csv("second.csv", [
            {"epoch": 1, "generator_loss": 1.0, "discriminator_loss": 1.0,
             "steps": 1, "samples": 1},
        ])

        with self.assertRaises(ValueError):
            GANExperimentComparator.compare({
                "first": first, "second": second
            })

    def test_rejects_invalid_epoch(self):
        first = self.create_csv("first.csv", [
            {"epoch": 0, "generator_loss": 1.0, "discriminator_loss": 1.0,
             "steps": 1, "samples": 1},
        ])
        second = self.create_csv("second.csv", [
            {"epoch": 1, "generator_loss": 1.0, "discriminator_loss": 1.0,
             "steps": 1, "samples": 1},
        ])

        with self.assertRaises(ValueError):
            GANExperimentComparator.compare({
                "first": first, "second": second
            })

    def test_rankings_reject_invalid_results(self):
        with self.assertRaises(ValueError):
            GANExperimentComparator.rankings({"only": {}})


if __name__ == "__main__":
    unittest.main()
