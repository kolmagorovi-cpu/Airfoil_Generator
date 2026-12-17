"""Проверки физических метрик, обновления весов и выбора лучшей эпохи."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.core import normalization
from src.core.pytorch_dataset import AirfoilDataset
from src.training.model import AirfoilNet
from src.training.train import train, train_epoch, validate


class TrainingTests(unittest.TestCase):
    def test_physical_metrics_and_uneven_batches(self):
        stats = {"targets": {
            "CL": {"mean": 1.0, "std": 2.0},
            "CD": {"mean": float(np.log(0.02)), "std": float(np.log(2))},
            "CM": {"mean": -0.1, "std": 0.05},
        }}
        targets = torch.tensor([[0., -1., -2.], [1., 1., 2.], [-1., 0., 0.]])
        loader = DataLoader(TensorDataset(torch.zeros(3, 20), targets), batch_size=2)
        model = nn.Linear(20, 3)
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
        before = copy.deepcopy(model.state_dict())
        metrics = validate(model, loader, nn.MSELoss(), torch.device("cpu"), stats)

        self.assertAlmostEqual(metrics["loss"], 4 / 3, places=6)
        np.testing.assert_allclose(list(metrics["mae"].values()), [4 / 3, 0.01, 0.1 / 1.5])
        np.testing.assert_allclose(
            list(metrics["rmse"].values()), np.sqrt([8 / 3, 0.0005 / 3, 0.02 / 3])
        )
        self.assertAlmostEqual(metrics["cd_mape_percent"], 50.0)
        self.assertFalse(model.training)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_epoch_updates_weights_and_reduces_loss(self):
        model = AirfoilNet(hidden_sizes=())
        for parameter in model.parameters():
            nn.init.zeros_(parameter)
        loader = DataLoader(
            TensorDataset(torch.zeros(5, 20), torch.ones(5, 3)), batch_size=2
        )
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        model.eval()
        first_loss = train_epoch(model, loader, criterion, optimizer, torch.device("cpu"))
        last_loss = train_epoch(model, loader, criterion, optimizer, torch.device("cpu"))
        self.assertTrue(model.training)
        self.assertLess(last_loss, first_loss)
        self.assertTrue(torch.all(model(torch.zeros(1, 20)) > 0))

    def test_training_saves_and_returns_best_epoch(self):
        rng = np.random.default_rng(42)
        cst = rng.normal(size=(5, 18))
        flow = np.column_stack((np.full(5, 1e6), np.arange(5)))
        targets = np.column_stack((np.arange(5), np.linspace(0.01, 0.03, 5), -np.arange(5)))
        stats = normalization.fit(cst, flow, targets)
        dataset = AirfoilDataset(np.column_stack((cst, flow)), targets, stats)
        loader = DataLoader(dataset, batch_size=2)
        states = []

        def controlled_validation(model, *args):
            metrics = validate(model, *args)
            states.append(copy.deepcopy(model.state_dict()))
            # Минимум на второй эпохе проверяет, что сохраняется не последняя.
            metrics["loss"] = [0.4, 0.2, 0.3][len(states) - 1]
            return metrics

        with tempfile.TemporaryDirectory() as directory:
            with patch("src.training.train.validate", side_effect=controlled_validation):
                model, history = train(
                    loader, loader, epochs=3, hidden_sizes=(8,),
                    output_dir=directory, device="cpu",
                )
            path = Path(directory)
            saved = torch.load(path / "best_model.pt", weights_only=True)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, states[1][name])
                torch.testing.assert_close(saved[name], states[1][name])
            self.assertTrue(any(
                not torch.equal(states[1][name], states[2][name]) for name in saved
            ))
            self.assertFalse(model.training)
            self.assertEqual(len(history), 3)
            self.assertEqual(json.loads((path / "history.json").read_text(encoding="utf-8")), history)
            self.assertEqual(normalization.load_stats(path / "normalization.json"), stats)


if __name__ == "__main__":
    unittest.main()
