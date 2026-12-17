"""Поиск крупных ошибок CD по геометрическим группам из split.py."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from src.core import normalization
from src.core.pytorch_dataset import DATASET_PATH, SPLIT_PATH, _read_profile
from src.training.model import AirfoilNet


def summarize_groups(profiles: pd.DataFrame) -> pd.DataFrame:
    """Сравнить группы с учётом количества профилей и расчётных режимов."""
    rows = []
    total_squared_error = profiles["squared_error_sum"].sum()
    for group, members in profiles.groupby("group"):
        mode_count = int(members["modes"].sum())
        bad_count = int(members["bad_modes"].sum())
        squared_error = members["squared_error_sum"].sum()
        rows.append({
            "group": int(group),
            "profiles": len(members),
            "profiles_with_bad_modes": int((members["bad_modes"] > 0).sum()),
            "modes": mode_count,
            "bad_modes": bad_count,
            "bad_modes_percent": 100 * bad_count / mode_count,
            # Здесь каждый профиль имеет одинаковый вес, независимо от числа режимов.
            "mean_profile_bad_percent": members["bad_modes_percent"].mean(),
            "cd_rmse": float(np.sqrt(squared_error / mode_count)),
            "squared_error_share_percent": (
                100 * squared_error / total_squared_error if total_squared_error > 0 else 0.
            ),
        })
    return pd.DataFrame(rows).sort_values("bad_modes_percent", ascending=False)


@torch.no_grad()
def analyze(
    model: nn.Module,
    stats: dict,
    dataset_path: str | Path = DATASET_PATH,
    split_path: str | Path = SPLIT_PATH,
    output_dir: str | Path = "runs/airfoil/cd_analysis",
    threshold_percent: float = 20.,
    batch_size: int = 256,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Проверить test и сохранить три CSV: профили, группы и проблемные режимы.

    Плохой режим: 100 * |CD_pred - CD| / CD > threshold_percent.
    Наличие одного плохого режима не означает, что весь профиль предсказан плохо:
    для этого нужно смотреть bad_modes_percent и cd_p95_percent.
    """
    if not np.isfinite(threshold_percent) or threshold_percent <= 0 or batch_size <= 0:
        raise ValueError("Порог ошибки и размер пакета должны быть положительными")
    with Path(split_path).open(encoding="utf-8") as file:
        split = json.load(file)
    names = split["test"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Тестовая выборка пуста или содержит повторы")
    if set(names) & (set(split["train"]) | set(split["validation"])):
        raise ValueError("Тестовые профили пересекаются с train или validation")

    model.eval()
    device = next(model.parameters()).device
    profile_rows = []
    bad_modes = []
    with zipfile.ZipFile(dataset_path) as archive:
        entries = {}
        for entry in archive.infolist():
            if entry.is_dir() or Path(entry.filename).suffix.lower() != ".json":
                continue
            name = Path(entry.filename).stem
            if name in entries:
                raise ValueError(f"Повтор профиля в архиве: {name}")
            entries[name] = entry

        for name in tqdm(names, desc="Анализ тестовых профилей", unit="профиль"):
            # Читаем один профиль, чтобы сразу сохранить его имя и режимы.
            group = split["groups"][name]
            _, inputs, targets = _read_profile(archive, entries[name], name)
            normalized_inputs = normalization.transform_inputs(inputs, stats)
            input_tensor = torch.tensor(normalized_inputs, dtype=torch.float32)
            predictions = []
            for batch in input_tensor.split(batch_size):
                normalized_prediction = model(batch.to(device)).cpu().numpy()
                predictions.append(normalization.inverse_targets(normalized_prediction, stats))
            predicted_cd = np.concatenate(predictions)[:, 1]
            actual_cd = targets[:, 1]

            # Считаем ошибки после обратной нормализации, в исходном масштабе CD.
            error = predicted_cd - actual_cd
            relative_error = 100 * np.abs(error) / actual_cd
            bad = relative_error > threshold_percent
            profile_rows.append({
                "profile": name, "group": group,
                "modes": len(inputs), "bad_modes": int(bad.sum()),
                "bad_modes_percent": 100 * bad.mean(),
                "cd_mae": np.abs(error).mean(),
                "cd_rmse": np.sqrt(np.square(error).mean()),
                "cd_mape_percent": relative_error.mean(),
                "cd_p95_percent": np.percentile(relative_error, 95),
                "cd_max_error_percent": relative_error.max(),
                "squared_error_sum": np.square(error).sum(),
            })
            bad_modes.append(pd.DataFrame({
                "profile": name, "group": group,
                "Re": inputs[bad, -2], "alpha": inputs[bad, -1],
                "CD_true": actual_cd[bad], "CD_pred": predicted_cd[bad],
                "CD_error": error[bad], "CD_error_percent": relative_error[bad],
            }))

    profiles = pd.DataFrame(profile_rows).sort_values("bad_modes_percent", ascending=False)
    groups = summarize_groups(profiles)
    modes = pd.concat(bad_modes, ignore_index=True).sort_values("CD_error_percent", ascending=False)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Сохранение отчётов в {output_dir}...", flush=True)
    profiles.to_csv(output_dir / "profiles.csv", index=False, encoding="utf-8-sig")
    groups.to_csv(output_dir / "groups.csv", index=False, encoding="utf-8-sig")
    modes.to_csv(output_dir / "bad_modes.csv", index=False, encoding="utf-8-sig")
    settings = {
        "coefficient": "CD", "threshold_percent": threshold_percent,
        "criterion": "100 * abs(CD_pred - CD_true) / CD_true > threshold_percent",
        "split_path": str(split_path), "dataset_path": str(dataset_path),
        "thickness_bounds": split["thickness_bounds"],
        "position_bound": split["position_bound"],
    }
    with (output_dir / "settings.json").open("w", encoding="utf-8") as file:
        json.dump(settings, file, ensure_ascii=False, indent=2)
    return profiles, groups


def main() -> None:
    """Загрузить лучшие веса и показать группы с наибольшей долей ошибок."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/airfoil"), help="Папка обучения")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Архив профилей")
    parser.add_argument("--split", type=Path, default=SPLIT_PATH, help="Разбиение с геометрическими группами")
    parser.add_argument("--threshold", type=float, default=20., help="Порог относительной ошибки CD, %")
    parser.add_argument("--hidden-sizes", type=int, nargs="*", default=[128, 128, 64], help="Архитектура при обучении")
    parser.add_argument("--activation", choices=["ReLU", "Tanh", "SiLU", "GELU"], default="ReLU", help="Активация при обучении")
    args = parser.parse_args()
    print("Загрузка лучших весов и статистик нормализации...", flush=True)
    stats = normalization.load_stats(args.run_dir / "normalization.json")
    activations = {"ReLU": nn.ReLU, "Tanh": nn.Tanh, "SiLU": nn.SiLU, "GELU": nn.GELU}
    model = AirfoilNet(args.hidden_sizes, activations[args.activation])
    weights = torch.load(args.run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    profiles, groups = analyze(
        model, stats, args.dataset, args.split,
        args.run_dir / "cd_analysis", threshold_percent=args.threshold,
    )
    print(f"Группы по доле режимов с ошибкой CD больше {args.threshold:g}%:")
    print(groups.to_string(index=False, float_format=lambda value: f"{value:.4g}"))
    print("Первые 10 профилей по доле проблемных режимов:")
    print(profiles[["profile", "group", "bad_modes_percent", "cd_mape_percent"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
