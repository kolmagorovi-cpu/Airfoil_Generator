"""Обучение AirfoilNet. Запуск из корня: python -m src.training.train."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.core import normalization
from src.core.pytorch_dataset import create_dataloaders
from src.training.model import AirfoilNet

COEFFICIENTS = ("CL", "CD", "CM")


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Обучить модель одну эпоху и вернуть среднюю потерю на объект."""
    model.train()
    total_loss = 0.0
    sample_count = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Градиенты в PyTorch накапливаются, поэтому перед пакетом обнуляем их.
        optimizer.zero_grad(set_to_none=True)
        predictions = model(inputs)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            raise ValueError("Ошибка обучения стала NaN или бесконечностью")

        # backward вычисляет градиенты, step изменяет веса по этим градиентам.
        loss.backward()
        optimizer.step()

        # Последний пакет может быть меньше остальных: учитываем его размер.
        batch_size = len(inputs)
        total_loss += loss.item() * batch_size
        sample_count += batch_size
    if sample_count == 0:
        raise ValueError("Обучающая выборка не содержит пакетов")
    return total_loss / sample_count


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    stats: dict,
) -> dict:
    """Вычислить потерю и физические метрики без изменения весов.

    MAE и RMSE вычисляются отдельно для CL, CD, CM. MAPE сопротивления
    равна среднему |CD_pred - CD| / CD в процентах. CD в датасете > 0.
    Для CL и CM MAPE не используется: они могут быть равны нулю.
    """
    model.eval()
    total_loss = 0.0
    sample_count = 0
    absolute_error = np.zeros(3)
    squared_error = np.zeros(3)
    cd_relative_error = 0.0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        predictions = model(inputs)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            raise ValueError("Ошибка валидации стала NaN или бесконечностью")
        batch_size = len(inputs)
        total_loss += loss.item() * batch_size
        sample_count += batch_size

        # MSE нужен в нормализованном масштабе, а инженерные метрики — в исходном.
        physical_predictions = normalization.inverse_targets(predictions.cpu().numpy(), stats)
        physical_targets = normalization.inverse_targets(targets.cpu().numpy(), stats)
        error = physical_predictions - physical_targets
        # axis=0 суммирует по примерам, сохраняя три отдельных коэффициента.
        absolute_error += np.abs(error).sum(axis=0)
        squared_error += np.square(error).sum(axis=0)
        cd_relative_error += (np.abs(error[:, 1]) / physical_targets[:, 1]).sum()

    if sample_count == 0:
        raise ValueError("Валидационная выборка не содержит пакетов")

    mae = {}
    rmse = {}
    for index, name in enumerate(COEFFICIENTS):
        mae[name] = float(absolute_error[index] / sample_count)
        rmse[name] = float(np.sqrt(squared_error[index] / sample_count))

    return {
        "loss": total_loss / sample_count,
        "mae": mae,
        "rmse": rmse,
        "cd_mape_percent": float(100 * cd_relative_error / sample_count),
    }


def train(
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    hidden_sizes: Sequence[int] = (128, 128, 64),
    activation: Callable[[], nn.Module] = nn.ReLU,
    output_dir: str | Path = "runs/airfoil",
    device: str | torch.device | None = None,
    seed: int = 42,
) -> tuple[AirfoilNet, list[dict]]:
    """Создать и обучить MLP с MSELoss и Adam; вернуть лучшую модель и историю.

    Загрузчики должны выдавать нормализованные пары (X, Y), а их Dataset —
    хранить одинаковые статистики обучения в атрибуте stats (AirfoilDataset).
    MSE усредняется по трём целям; CD представлен нормализованным log(CD).

    В output_dir сохраняются best_model.pt (state_dict), normalization.json
    и history.json. Файлы предыдущего запуска в этой папке перезаписываются.
    Для загрузки весов нужно создать AirfoilNet с той же архитектурой.
    seed задаёт инициализацию модели; перемешивание задаётся в загрузчике.
    """
    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("Число эпох и скорость обучения должны быть положительными")
    stats = train_loader.dataset.stats
    if stats != val_loader.dataset.stats:
        raise ValueError("Train и validation должны использовать одинаковые статистики")

    # 1. Создаём модель, функцию потерь и оптимизатор.
    torch.manual_seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model = AirfoilNet(hidden_sizes=hidden_sizes, activation=activation).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # 2. Подготавливаем файлы результатов.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    normalization.save_stats(stats, output_dir / "normalization.json")
    weights_path = output_dir / "best_model.pt"
    best_loss = float("inf")
    history = []

    # 3. Одна эпоха: обучение на train, затем проверка на validation.
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        metrics = validate(model, val_loader, criterion, device, stats)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": metrics["loss"],
            "val_mae": metrics["mae"],
            "val_rmse": metrics["rmse"],
            "val_cd_mape_percent": metrics["cd_mape_percent"],
        })
        # Test здесь не используется: лучшую модель выбираем по validation.
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            torch.save(model.state_dict(), weights_path)

        with (output_dir / "history.json").open("w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=2, allow_nan=False)
        print(
            f"Эпоха {epoch}/{epochs}: MSE обучения = {train_loss:.6f}, "
            f"MSE валидации = {metrics['loss']:.6f}"
        )
        print("  Валидация: ошибки в физических единицах")
        for name in COEFFICIENTS:
            print(
                f"    {name}: MAE = {metrics['mae'][name]:.6g}, "
                f"RMSE = {metrics['rmse'][name]:.6g}"
            )
        print(f"    CD: MAPE = {metrics['cd_mape_percent']:.2f}%")

    # 4. Возвращаем веса лучшей эпохи, которая может отличаться от последней.
    best_weights = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(best_weights)
    model.eval()
    return model, history


def main() -> None:
    """Получить загрузчики и запустить обучение с настройками по умолчанию."""
    # Основные настройки запуска удобно менять здесь.
    batch_size = 256
    epochs = 100
    learning_rate = 0.001
    hidden_sizes = (128, 128, 64)

    train_loader, val_loader, _ = create_dataloaders(batch_size=batch_size)
    train(
        train_loader,
        val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        hidden_sizes=hidden_sizes,
        activation=nn.ReLU,
        output_dir="runs/airfoil",
    )


if __name__ == "__main__":
    main()
