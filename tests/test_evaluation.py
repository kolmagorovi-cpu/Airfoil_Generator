"""Проверки метрик и полного пути от тестового архива до графиков."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.training.evaluate import calculate_metrics, create_test_loader, evaluate
from src.training.plot_results import plot_history, plot_predictions


class EvaluationTests(unittest.TestCase):
    def test_known_metrics_and_constant_target(self):
        actual = np.array([[0., 0.01, -1.], [2., 0.02, -1.]])
        predicted = np.array([[1., 0.02, -1.], [1., 0.01, -1.]])
        metrics = calculate_metrics(actual, predicted)
        self.assertEqual(metrics["CL"], {"mae": 1., "rmse": 1., "r2": 0.})
        self.assertAlmostEqual(metrics["CD"]["mape_percent"], 75.)
        self.assertAlmostEqual(metrics["CD"]["r2"], -3.)
        self.assertIsNone(metrics["CM"]["r2"])

    def test_archive_evaluation_and_plots(self):
        stats = {
            "inputs": {"CST": {"mean": [0.] * 18, "std": [1.] * 18},
                       "Re": {"mean": 0., "std": 1.}, "alpha": {"mean": 0., "std": 1.}},
            "targets": {"CL": {"mean": 1., "std": 1.},
                        "CD": {"mean": float(np.log(0.02)), "std": 1.},
                        "CM": {"mean": -0.1, "std": 1.}},
        }
        profile = {
            "name": "test_profile",
            "cst": {"upper_weights": [0.] * 8, "lower_weights": [0.] * 8,
                    "leading_edge_weight": 0., "TE_thickness": 0.},
            "xfoil": [{"Re": 1e6, "alpha": 0., "aerodynamics": [1., 0.02, 0., -0.1]}] * 3,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with zipfile.ZipFile(path / "data.zip", "w") as archive:
                archive.writestr("test_profile.json", json.dumps(profile))
                # Нетестовые данные не должны читаться или участвовать в нормализации.
                archive.writestr("train_profile.json", "невалидный JSON")
            (path / "split.json").write_text(json.dumps({
                "train": ["train_profile"], "validation": ["val_profile"], "test": ["test_profile"]
            }), encoding="utf-8")
            with patch("src.core.normalization.fit", side_effect=AssertionError("Повторная нормализация")):
                loader = create_test_loader(path / "data.zip", path / "split.json", stats, batch_size=2)
            model = nn.Linear(20, 3)
            nn.init.zeros_(model.weight)
            nn.init.zeros_(model.bias)
            metrics = evaluate(model, loader, path)
            self.assertEqual(metrics["samples"], 3)
            self.assertAlmostEqual(metrics["normalized_mse"], 0.)
            self.assertAlmostEqual(metrics["CD"]["mape_percent"], 0.)
            saved = json.loads((path / "test_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, metrics)
            data = np.genfromtxt(path / "test_predictions.csv", delimiter=",", names=True)
            np.testing.assert_allclose(data["CD_pred"], 0.02)
            np.testing.assert_allclose(data["CM_true"], -0.1)
            history = [{"epoch": 1, "train_loss": 1., "val_loss": 1.,
                        "val_mae": dict.fromkeys(("CL", "CD", "CM"), 0.1),
                        "val_rmse": dict.fromkeys(("CL", "CD", "CM"), 0.2),
                        "val_cd_mape_percent": 10.}]
            (path / "history.json").write_text(json.dumps(history), encoding="utf-8")
            plot_history(path / "history.json", path / "plots")
            plot_predictions(path / "test_predictions.csv", path / "plots")
            images = list((path / "plots").glob("*.png"))
            self.assertEqual(len(images), 5)
            for image in images:
                self.assertEqual(image.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
