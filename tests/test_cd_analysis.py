"""Проверка привязки ошибок к профилям и сохранённым геометрическим группам."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from torch import nn

from src.training.analyze_cd_errors import analyze


class CDAnalysisTests(unittest.TestCase):
    def test_profile_groups_and_unequal_mode_counts(self):
        stats = {
            "inputs": {"CST": {"mean": [0.] * 18, "std": [1.] * 18},
                       "Re": {"mean": 0., "std": 1.}, "alpha": {"mean": 0., "std": 1.}},
            "targets": {"CL": {"mean": 0., "std": 1.},
                        "CD": {"mean": float(np.log(0.02)), "std": 1.},
                        "CM": {"mean": 0., "std": 1.}},
        }
        model = nn.Linear(20, 3)
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            split = {"test": ["a", "b", "c"], "train": ["train"], "validation": [],
                     "groups": {"a": 0, "b": 1, "c": 0},
                     "thickness_bounds": [0.084344, 0.148738], "position_bound": 0.30625}
            (path / "split.json").write_text(json.dumps(split), encoding="utf-8")
            with zipfile.ZipFile(path / "data.zip", "w") as archive:
                archive.writestr("train.json", "не должен читаться")
                for name, drag_values in {"a": [0.01, 0.02], "b": [0.04] * 3, "c": [0.02]}.items():
                    profile = {"name": name,
                               "cst": {"upper_weights": [0.] * 8, "lower_weights": [0.] * 8,
                                       "leading_edge_weight": 0., "TE_thickness": 0.},
                               "xfoil": [{"Re": 1e6, "alpha": index,
                                          "aerodynamics": [0., cd, 0., 0.]}
                                         for index, cd in enumerate(drag_values)]}
                    archive.writestr(name + ".json", json.dumps(profile))
            profiles, groups = analyze(
                model, stats, path / "data.zip", path / "split.json", path / "reports",
                threshold_percent=20, batch_size=2,
            )
            profiles = profiles.set_index("profile")
            groups = groups.set_index("group")
            self.assertEqual(profiles.loc["a", "bad_modes"], 1)
            self.assertEqual(profiles.loc["c", "bad_modes"], 0)
            self.assertAlmostEqual(groups.loc[0, "bad_modes_percent"], 100 / 3)
            self.assertAlmostEqual(groups.loc[0, "mean_profile_bad_percent"], 25.)
            self.assertEqual(groups.loc[1, "bad_modes_percent"], 100.)
            self.assertAlmostEqual(groups["squared_error_share_percent"].sum(), 100.)
            modes = pd.read_csv(path / "reports" / "bad_modes.csv")
            self.assertEqual(len(modes), 4)
            self.assertEqual(modes.iloc[0]["profile"], "a")
            self.assertEqual(modes.iloc[0]["alpha"], 0)
            self.assertAlmostEqual(modes.iloc[0]["CD_error_percent"], 100.)
            self.assertTrue((path / "reports" / "settings.json").exists())


if __name__ == "__main__":
    unittest.main()
