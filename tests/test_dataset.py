"""Проверки разделения, нормализации и мини-пакетов на небольшом ZIP."""

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
import torch
from numpy.testing import assert_allclose
from torch.utils.data import RandomSampler, SequentialSampler

from src.core.pytorch_dataset import CST_COLUMNS, create_dataloaders
from src.core import normalization


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.split = self.folder / "split.json"
        self.stats_path = self.folder / "stats.json"
        self.splits = {"train": ["a", "b"], "validation": ["v"], "test": ["t"]}
        self.split.write_text(json.dumps(self.splits), encoding="utf-8")
        self.cst = pd.DataFrame([
            {"name": name, **{column: value for column in CST_COLUMNS}}
            for name, value in [("t", 200.), ("b", 3.), ("v", 100.), ("a", 1.)]
        ])
        # У профиля a три режима, у b один: CST не должен взвешиваться режимами.
        self.aero = pd.DataFrame([
            {"name": name, "Re": re, "alpha": alpha, "CL": cl, "CD": cd, "CM": cm}
            for name, re, alpha, cl, cd, cm in [
                ("a", 1e5, -2., -0.2, 0.01, -0.1),
                ("v", 1e7, 12., 3., 0.2, 0.5),
                ("a", 2e5, 0., 0.1, 0.02, -0.2),
                ("b", 3e5, 2., 0.5, 0.03, -0.3),
                ("t", 2e7, 15., 4., 0.3, 0.8),
                ("a", 4e5, 4., 0.8, 0.04, -0.4),
            ]
        ])
        self.write_archive()

    def write_archive(self):
        with zipfile.ZipFile(self.folder / "dataset.zip", "w") as archive:
            for _, row in self.cst.iterrows():
                values = row[CST_COLUMNS].to_numpy(dtype=float).tolist()
                profile = {
                    "name": row["name"],
                    "cst": {
                        "upper_weights": values[:8], "lower_weights": values[8:16],
                        "leading_edge_weight": values[16], "TE_thickness": values[17],
                    },
                    "xfoil": [
                        {"Re": mode.Re, "alpha": mode.alpha,
                         "aerodynamics": [mode.CL, mode.CD, 999., mode.CM, 888.]}
                        for mode in self.aero[self.aero.name == row["name"]].itertuples()
                    ],
                }
                archive.writestr(row["name"] + ".json", json.dumps(profile))

    def loaders(self, **kwargs):
        return create_dataloaders(
            self.folder / "dataset.zip", self.split, stats_path=self.stats_path, batch_size=3, **kwargs
        )

    def test_train_only_statistics_and_round_trip(self):
        train, val, test = self.loaders()
        stats = normalization.load_stats(self.stats_path)
        self.assertEqual(stats, train.dataset.stats)
        self.assertEqual(stats, val.dataset.stats)
        self.assertEqual(stats, test.dataset.stats)
        assert_allclose(stats["inputs"]["CST"]["mean"], [2.] * 18)
        assert_allclose(stats["inputs"]["CST"]["std"], [1.] * 18)
        for loader, split in zip((train, val, test), self.splits):
            rows = pd.concat([
                self.aero[self.aero.name == name]
                for name in self.cst.name if name in self.splits[split]
            ])
            restored_x = normalization.inverse_inputs(loader.dataset.inputs.numpy(), stats)
            restored_y = normalization.inverse_targets(loader.dataset.targets.numpy(), stats)
            assert_allclose(restored_x[:, -2:], rows[["Re", "alpha"]], rtol=2e-6, atol=1e-6)
            assert_allclose(restored_y, rows[["CL", "CD", "CM"]], rtol=2e-6, atol=1e-6)
            expected_cst = self.cst.set_index("name").loc[rows.name, CST_COLUMNS]
            assert_allclose(restored_x[:, :18], expected_cst)
        self.aero.loc[self.aero.name.isin(["v", "t"]), "CL"] = 1e6
        self.cst.loc[self.cst.name.isin(["v", "t"]), CST_COLUMNS] = 1e5
        self.write_archive()
        self.assertEqual(self.loaders()[0].dataset.stats, stats)

    def test_batches_and_reproducibility(self):
        train, val, test = self.loaders()
        self.assertEqual([len(x.dataset) for x in (train, val, test)], [4, 1, 1])
        self.assertIsInstance(train.sampler, RandomSampler)
        self.assertIsInstance(val.sampler, SequentialSampler)
        self.assertIsInstance(test.sampler, SequentialSampler)
        batches = list(train)
        self.assertEqual([len(x) for x, _ in batches], [3, 1])
        for x, y in batches:
            self.assertEqual(x.shape[1], 20)
            self.assertEqual(y.shape[1], 3)
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(y.dtype, torch.float32)
        repeated = list(self.loaders()[0])
        for (x, y), (xx, yy) in zip(batches, repeated):
            self.assertTrue(torch.equal(x, xx))
            self.assertTrue(torch.equal(y, yy))

    def test_invalid_splits(self):
        for validation in (["a"], ["missing"], [], ["v", "v"]):
            with self.subTest(validation=validation):
                self.split.write_text(json.dumps({**self.splits, "validation": validation}))
                with self.assertRaises(ValueError):
                    self.loaders()

    def test_invalid_archive_data(self):
        for column, value in [("CD", 0.), ("Re", -1.), ("CM", np.nan)]:
            with self.subTest(column=column):
                original = self.aero.loc[0, column]
                self.aero.loc[0, column] = value
                self.write_archive()
                with self.assertRaises(ValueError):
                    self.loaders()
                self.aero.loc[0, column] = original
        self.aero = self.aero[self.aero.name != "a"]
        self.write_archive()
        with self.assertRaises(ValueError):
            self.loaders()

    def test_duplicate_archive_member(self):
        with zipfile.ZipFile(self.folder / "dataset.zip", "a") as archive:
            # Повтор идентификатора в другом каталоге также недопустим.
            archive.writestr("nested/a.json", archive.read("a.json"))
        with self.assertRaisesRegex(ValueError, "Повтор профиля"):
            self.loaders()

    def test_malformed_profile(self):
        mutations = [
            lambda p: p.update(name="wrong"),
            lambda p: p["cst"].update(upper_weights=[1.] * 7),
            lambda p: p["cst"].update(leading_edge_weight="1"),
            lambda p: p["xfoil"][0].update(aerodynamics=[1., 0.1]),
        ]
        for mutate in mutations:
            self.write_archive()
            with zipfile.ZipFile(self.folder / "dataset.zip") as archive:
                entries = {name: archive.read(name) for name in archive.namelist()}
            profile = json.loads(entries["a.json"])
            mutate(profile)
            entries["a.json"] = json.dumps(profile).encode()
            with zipfile.ZipFile(self.folder / "dataset.zip", "w") as archive:
                for name, payload in entries.items():
                    archive.writestr(name, payload)
            with self.assertRaisesRegex(ValueError, "профиля a"):
                self.loaders()

    def test_spawn_worker(self):
        # Проверяем сериализацию Dataset при запуске отдельного процесса Windows.
        val = self.loaders(num_workers=1)[1]
        x, y = next(iter(val))
        self.assertEqual(tuple(x.shape), (1, 20))
        self.assertEqual(tuple(y.shape), (1, 3))


if __name__ == "__main__":
    unittest.main()
