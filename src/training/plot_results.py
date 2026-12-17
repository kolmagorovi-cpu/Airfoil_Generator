"""Сохранение графиков обучения и тестовой оценки в PNG без открытия окон."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COEFFICIENTS = ("CL", "CD", "CM")


def _save(fig, path: Path) -> None:
    """Сохранить и закрыть рисунок."""
    print(f"  Сохранение {path.name}...", flush=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  Готово: {path}", flush=True)


def plot_history(history_path, output_dir) -> None:
    """Построить потери и физические метрики по эпохам."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Чтение истории: {history_path}...", flush=True)
    with Path(history_path).open(encoding="utf-8") as file:
        history = json.load(file)
    print(f"Загружено эпох: {len(history)}", flush=True)
    epochs = []
    train_losses = []
    validation_losses = []
    for row in history:
        epochs.append(row["epoch"])
        train_losses.append(row["train_loss"])
        validation_losses.append(row["val_loss"])

    # Первый рисунок показывает, как меняется функция потерь.
    print("[1/2] Построение графика потерь...", flush=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Обучение")
    ax.plot(epochs, validation_losses, label="Валидация")
    ax.set(xlabel="Эпоха", ylabel="MSE нормализованных целей", title="История обучения")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, output_dir / "loss.png")

    # На втором рисунке у каждого коэффициента своя шкала физических ошибок.
    print("[2/2] Построение графиков валидационных метрик...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, name in zip(axes.flat, COEFFICIENTS):
        ax.plot(epochs, [row["val_mae"][name] for row in history], label="MAE")
        ax.plot(epochs, [row["val_rmse"][name] for row in history], label="RMSE")
        ax.set(xlabel="Эпоха", ylabel="Ошибка в физических единицах", title=name)
        ax.legend()
        ax.grid(alpha=0.3)
    axes[1, 1].plot(epochs, [row["val_cd_mape_percent"] for row in history])
    axes[1, 1].set(xlabel="Эпоха", ylabel="MAPE, %", title="Относительная ошибка CD")
    _save(fig, output_dir / "validation_metrics.png")


def plot_predictions(predictions_path, output_dir) -> None:
    """Построить сравнение с истиной, распределения ошибок и ошибку CD."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Чтение предсказаний: {predictions_path}...", flush=True)
    data = np.atleast_1d(np.genfromtxt(predictions_path, delimiter=",", names=True))
    print(f"Загружено расчётных режимов: {len(data)}", flush=True)
    print("[1/3] Построение сравнения предсказаний с истинными значениями...", flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, name in zip(axes, COEFFICIENTS):
        actual = data[f"{name}_true"]
        predicted = data[f"{name}_pred"]
        ax.scatter(actual, predicted, s=5, alpha=0.25)
        low = min(actual.min(), predicted.min())
        high = max(actual.max(), predicted.max())
        if low == high:
            low, high = low - 0.01, high + 0.01
        # На пунктирной линии предсказание точно равно истинному значению.
        ax.plot([low, high], [low, high], "k--")
        ax.set(xlabel="Истинное значение", ylabel="Предсказание", title=name,
               xlim=(low, high), ylim=(low, high))
        ax.set_aspect("equal", adjustable="box")
    _save(fig, output_dir / "predictions.png")

    print("[2/3] Построение распределений ошибок...", flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, COEFFICIENTS):
        ax.hist(data[f"{name}_error"], bins=50)
        ax.axvline(0, color="black", linestyle="--")
        ax.set(xlabel="Предсказание − истина", ylabel="Число примеров", title=name)
    _save(fig, output_dir / "errors.png")

    print("[3/3] Построение относительной ошибки CD...", flush=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(data["CD_true"], data["CD_absolute_relative_error_percent"], s=5, alpha=0.25)
    ax.set(xlabel="Истинное CD", ylabel="Абсолютная относительная ошибка, %",
           xscale="log", title="Ошибка сопротивления на тестовой выборке")
    ax.grid(alpha=0.3)
    _save(fig, output_dir / "cd_relative_error.png")


def main() -> None:
    """Построить доступные графики для выбранного запуска."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/airfoil"), help="Папка результатов")
    args = parser.parse_args()
    output_dir = args.run_dir / "plots"
    history_path = args.run_dir / "history.json"
    if history_path.exists():
        plot_history(history_path, output_dir)
        print(f"Графики истории сохранены в {output_dir}", flush=True)
    else:
        print(f"Пропущено: файл {history_path} ещё не создан")

    predictions_path = args.run_dir / "test_predictions.csv"
    if predictions_path.exists():
        plot_predictions(predictions_path, output_dir)
        print(f"Графики тестовой оценки сохранены в {output_dir}", flush=True)
    else:
        print(f"Пропущено: файл {predictions_path} ещё не создан")


if __name__ == "__main__":
    main()
