"""Оценка лучших весов на тестовых профилях с сохранённой нормализацией."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.core import normalization
from src.core.pytorch_dataset import AirfoilDataset, DATASET_PATH, SPLIT_PATH, _read_profile
from src.training.model import AirfoilNet

COEFFICIENTS = ("CL", "CD", "CM")


def create_test_loader(dataset_path, split_path, stats, batch_size=256) -> DataLoader:
    """Прочитать только test, не вычисляя статистики заново."""
    with Path(split_path).open(encoding="utf-8") as file:
        split = json.load(file)
    names = split["test"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Тестовая выборка пуста или содержит повторы")
    if set(names) & (set(split["train"]) | set(split["validation"])):
        raise ValueError("Тестовые профили пересекаются с train или validation")
    input_batches = []
    target_batches = []
    with zipfile.ZipFile(dataset_path) as archive:
        members = {}
        for entry in archive.infolist():
            if entry.is_dir() or Path(entry.filename).suffix.lower() != ".json":
                continue
            name = Path(entry.filename).stem
            if name in members:
                raise ValueError(f"Повтор профиля в архиве: {name}")
            members[name] = entry
        for name in tqdm(names, desc="Чтение тестовых профилей", unit="профиль"):
            _, inputs, targets = _read_profile(archive, members[name], name)
            input_batches.append(inputs)
            target_batches.append(targets)
    # Объединяем расчётные режимы всех тестовых профилей в одну таблицу.
    print("Подготовка и нормализация тестовых данных...", flush=True)
    inputs = np.concatenate(input_batches)
    targets = np.concatenate(target_batches)
    dataset = AirfoilDataset(inputs, targets, stats)
    print(f"Подготовлено расчётных режимов: {len(dataset)}", flush=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """MAE, RMSE, R² в физических единицах и MAPE CD в процентах.

    Для постоянной цели R² не определён и сохраняется как null в JSON.
    """
    error = predicted - actual
    result = {}
    for index, name in enumerate(COEFFICIENTS):
        coefficient_error = error[:, index]
        coefficient_actual = actual[:, index]
        mae = np.abs(coefficient_error).mean()
        rmse = np.sqrt(np.square(coefficient_error).mean())

        # R² сравнивает модель с постоянным прогнозом, равным среднему цели.
        residual = np.square(coefficient_error).sum()
        variation = np.square(coefficient_actual - coefficient_actual.mean()).sum()
        r2 = None
        if variation > 0:
            r2 = float(1 - residual / variation)
        result[name] = {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": r2,
        }
    cd_relative_error = np.abs(error[:, 1]) / actual[:, 1]
    result["CD"]["mape_percent"] = float(cd_relative_error.mean() * 100)
    return result


def save_predictions(actual: np.ndarray, predicted: np.ndarray, path: Path) -> None:
    """Записать физические значения и ошибки в CSV: по одной строке на режим."""
    column_names = []
    columns = []
    for index, name in enumerate(COEFFICIENTS):
        actual_values = actual[:, index]
        predicted_values = predicted[:, index]
        errors = predicted_values - actual_values
        column_names.extend([f"{name}_true", f"{name}_pred", f"{name}_error"])
        columns.extend([actual_values, predicted_values, errors])

    cd_relative_error = np.abs(predicted[:, 1] - actual[:, 1]) / actual[:, 1]
    column_names.append("CD_absolute_relative_error_percent")
    columns.append(100 * cd_relative_error)

    table = np.column_stack(columns)
    header = ",".join(column_names)
    np.savetxt(path, table, delimiter=",", header=header, comments="")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, output_dir="runs/airfoil") -> dict:
    """Сохранить test_metrics.json и test_predictions.csv; вернуть метрики.

    CSV содержит физические значения и ошибки (предсказание минус истина).
    Модель должна быть заранее загружена; статистики берутся из Dataset.
    """
    device = next(model.parameters()).device
    model.eval()
    actual_batches = []
    predicted_batches = []
    squared_error = 0.0
    element_count = 0
    stats = loader.dataset.stats

    # 1. Получаем предсказания пакетами, без расчёта градиентов.
    for inputs, targets in tqdm(loader, desc="Расчёт предсказаний", unit="пакет"):
        inputs = inputs.to(device)
        predictions = model(inputs).cpu()
        normalized_error = predictions.double() - targets.double()
        squared_error += normalized_error.square().sum().item()
        element_count += targets.numel()

        physical_targets = normalization.inverse_targets(targets.numpy(), stats)
        physical_predictions = normalization.inverse_targets(predictions.numpy(), stats)
        actual_batches.append(physical_targets)
        predicted_batches.append(physical_predictions)
    if not actual_batches:
        raise ValueError("Тестовая выборка пуста")

    # 2. Считаем метрики по всей тестовой выборке.
    print("Вычисление метрик тестовой выборки...", flush=True)
    actual = np.concatenate(actual_batches)
    predicted = np.concatenate(predicted_batches)
    metrics = calculate_metrics(actual, predicted)
    metrics["normalized_mse"] = squared_error / element_count
    metrics["samples"] = len(actual)

    # 3. Сохраняем численные результаты для анализа и построения графиков.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Сохранение метрик: {output_dir / 'test_metrics.json'}", flush=True)
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Сохранение предсказаний: {output_dir / 'test_predictions.csv'}", flush=True)
    save_predictions(actual, predicted, output_dir / "test_predictions.csv")
    print("Оценка завершена. Результаты сохранены.", flush=True)
    return metrics


def main() -> None:
    """Загрузить веса; параметры архитектуры должны совпадать с обучением."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/airfoil"), help="Папка обучения")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Архив профилей")
    parser.add_argument("--split", type=Path, default=SPLIT_PATH, help="Разбиение, использованное при обучении")
    parser.add_argument("--hidden-sizes", type=int, nargs="*", default=[128, 128, 64], help="Размеры скрытых слоёв")
    parser.add_argument("--activation", choices=["ReLU", "Tanh", "SiLU", "GELU"], default="ReLU", help="Активация при обучении")
    parser.add_argument("--batch-size", type=int, default=256, help="Размер пакета")
    args = parser.parse_args()
    print("Загрузка статистик нормализации и весов модели...", flush=True)
    stats = normalization.load_stats(args.run_dir / "normalization.json")
    activation_functions = {
        "ReLU": nn.ReLU,
        "Tanh": nn.Tanh,
        "SiLU": nn.SiLU,
        "GELU": nn.GELU,
    }
    activation = activation_functions[args.activation]
    model = AirfoilNet(hidden_sizes=args.hidden_sizes, activation=activation)
    weights = torch.load(args.run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    print("Модель загружена. Устройство: CPU.", flush=True)
    loader = create_test_loader(args.dataset, args.split, stats, args.batch_size)
    metrics = evaluate(model, loader, args.run_dir)
    print("Метрики тестовой выборки:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
