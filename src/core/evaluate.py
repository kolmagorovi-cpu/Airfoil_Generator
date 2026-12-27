from pathlib import Path  # Пути сохранения результатов
import torch  # Математические операции над тензорами
from torch import Tensor  # Аннотация типов
import matplotlib.pyplot as plt  # Построение графиков

import pandas as pd  # Группировка табличных данных
import numpy as np  # Обработка числовых массивов

def calculate_errors(
    targets: dict[str, Tensor],
    predictions: dict[str, Tensor],
    thresholds: dict[str, float]
) -> dict:
    errors = {}  # Словарь рассчитанных погрешностей

    for key in targets:
        y = targets[key]  # Эталонные значения
        y_pred = predictions[key]  # Предсказанные значения
        if y.shape != y_pred.shape:
            raise ValueError(f"Несовпадение размерностей: {key}")

        if not torch.isfinite(y).all() or not torch.isfinite(y_pred).all():
            raise ValueError(f"Обнаружены NaN или Inf: {key}")

        signed_error = y_pred - y  # Знаковая погрешность
        absolute_error = torch.abs(signed_error)  # Абсолютная погрешность
        threshold = thresholds[key]  # Порог текущего коэффициента
        mask = torch.abs(y) > threshold  # Допустимые наблюдения
        relative_error = torch.full_like(y, float("nan"))

        relative_error[mask] = (
        absolute_error[mask] / torch.abs(y[mask]) * 100
        )
        errors[key] = {
        "signed": signed_error,
        "relative": relative_error,
        "absolute": absolute_error,  # Абсолютная погрешность
        "relative_mask": mask
        }

    return errors  # Результаты расчёта всех погрешностей

def plot_errors(
    errors: dict,
    save_path: str | Path | None = None,
    bins: int = 100
) -> None:

    keys = list(errors.keys())  # Названия аэродинамических коэффициентов

    fig, axes = plt.subplots(
        nrows=2,  # Два типа погрешности
        ncols=len(keys),  # Количество коэффициентов
        figsize=(15, 8),  # Размер окна в дюймах
        layout="constrained",  # Автоматическое расположение элементов
        squeeze=False  # Всегда возвращаем двумерный массив осей
    )

    for i, key in enumerate(keys):

        absolute = errors[key]["absolute"]  # Абсолютные погрешности
        relative = errors[key]["relative"]  # Относительные погрешности
        absolute = absolute[torch.isfinite(absolute)]
        relative = relative[torch.isfinite(relative)]
        absolute = absolute.detach().cpu().numpy().ravel()
        relative = relative.detach().cpu().numpy().ravel()

        axes[0, i].hist(
        absolute,
        bins=bins,  # Количество интервалов
        edgecolor="black",  # Цвет границ столбцов
        linewidth=0.3  # Толщина границ
        )
        axes[1, i].hist(
                relative,
                bins=bins,
                edgecolor="black",
                linewidth=0.3
        )

        axes[0, i].set_title(f"{key}: Absolute error")
        axes[0, i].set_xlabel("Absolute error")
        axes[0, i].set_ylabel("Sample count")

        axes[1, i].set_title(f"{key}: Relative error")
        axes[1, i].set_xlabel("Relative error, %")
        axes[1, i].set_ylabel("Sample count")

        axes[0, i].grid(True, alpha=0.3)
        axes[1, i].grid(True, alpha=0.3)
    fig.suptitle("Neural network prediction errors")
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    
    #plt.show()  # Отображаем графическое окно
    #plt.close(fig)  # Освобождаем ресурсы после закрытия

def plot_errors_by_group_and_flow(
    errors: dict,
    groups: Tensor,
    reynolds: Tensor,
    alpha: Tensor,
    save_dir: str | Path | None = None
) -> None:
    keys = ["CL", "CD", "CM"]  # Исследуемые коэффициенты

    df = pd.DataFrame({
        "group": groups.detach().cpu().numpy().ravel(),
        "Re": reynolds.detach().cpu().numpy().ravel(),
        "alpha": alpha.detach().cpu().numpy().ravel()
    })

    for key in keys:
        df[key] = (
            errors[key]["relative"]
            .detach().cpu().numpy().ravel()
        )
    grouped = df.groupby(
    ["group", "Re", "alpha"],  # Признаки группировки
    as_index=False )[keys].mean()  # Усреднение погрешностей
    re_values = np.sort(df["Re"].unique())  # Все значения Re
    alpha_values = np.sort(df["alpha"].unique())  # Все углы атаки

    colors = plt.get_cmap("turbo")(np.linspace(0, 
                                               1, 
                                               len(re_values))
                                               )

    y_limits = {}

    for key in keys:
        maximum = grouped[key].max()
        y_limits[key] = (
            1.05 * maximum
            if np.isfinite(maximum) and maximum > 0
            else 1.0
        )

    for group_id in range(6):

        group_data = grouped[grouped["group"] == group_id]

        fig, axes = plt.subplots(
            1, 3,
            figsize=(16, 5),
            sharex=True,
            layout="constrained"
        )

        fig.suptitle(f"Airfoil group {group_id}")

        for ax, key in zip(axes, keys):
            for re, color in zip(re_values, colors):
                flow_data = group_data[group_data["Re"] == re]
                curve = (flow_data.set_index("alpha")[key].reindex(alpha_values))

                ax.plot(
                    alpha_values,
                    curve.to_numpy(),
                    color=color,
                    marker="o",
                    markersize=3,
                    linewidth=1.5,
                    label=f"Re = {re:,.0f}"
                )

            ax.set_title(key)  # Название коэффициента
            ax.set_xlabel(r"$\alpha$, deg")  # Угол атаки
            ax.set_ylabel("Relative error, %")
            ax.set_ylim(0, y_limits[key])  # Общий масштаб
            ax.set_xlim(alpha_values.min(), alpha_values.max())
            ax.grid(True, alpha=0.3)


        handles, labels = axes[0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=min(6, len(re_values))
        )

        if save_dir is not None:
            directory = Path(save_dir)
            directory.mkdir(parents=True, exist_ok=True)

            fig.savefig(
                directory / f"group_{group_id}_relative_errors.png",
                dpi=300
            )

    #plt.show()  # Отображаем все шесть окон

def evaluate(
    targets: dict[str, Tensor],
    predictions: dict[str, Tensor],
    thresholds: dict[str, float],
    groups: Tensor,
    reynolds: Tensor,
    alpha: Tensor,
    save_dir: str | Path | None = None,
    show_plots: bool = True,
    histogram_bins: int = 100
) -> dict:

    #Рассчитываем погрешности
    errors = calculate_errors(
    targets,
    predictions,
    thresholds
    )

    #Формируем путь сохранения

    save_path = None  # По умолчанию не сохраняем изображения

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / "prediction_errors.png"

    #Строим графики

    plot_errors(errors, save_path=save_path, bins=histogram_bins)

    plot_errors_by_group_and_flow(
        errors,
        groups,
        reynolds,
        alpha,
        save_dir=save_dir
    )

    if show_plots:
        plt.show(block=True)  # Отображаем графические окна

    return errors  # Возвращаем рассчитанные погрешности