from pathlib import Path  # Работа с путями

import torch  # Тензорные вычисления
from torch.utils.data import DataLoader, TensorDataset  # Пакетная обработка

from dataloader import load_prepared_dataset  # Загрузка датасета
from predict import load_checkpoint, load_model, predict  # Инференс
from normalization import inverse_normalize  # Денормализация
from evaluate import evaluate  # Оценка точности

from model import AirfoilNet  # Тип модели
from torch import Tensor  # Тип тензора
from tqdm import tqdm  # Индикатор выполнения инференса

import json  # Чтение конфигурации тестирования



ROOT_DIR = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT_DIR / "ML" / "runs"

TEST_CONFIG_PATH = ROOT_DIR / "ML" / "configs" / "test.json"

def load_test_data() -> dict:
    prepared = load_prepared_dataset()  # Загружаем prepared_dataset.pt
    test_data = prepared["datasets"]["test"]  # Извлекаем тестовую выборку
    result = {
    "X": test_data["X"],  # Нормализованные входные данные
    "Y": test_data["Y"],  # Нормализованные эталонные значения
    "metadata": test_data["metadata"],  # Происхождение наблюдений
    "stats": prepared["stats"],  # Статистика нормализации
    "x_keys": prepared["x_keys"],  # Порядок входных признаков
    "y_keys": prepared["y_keys"],  # Порядок выходных признаков
    "methods": prepared["methods"]  # Методы нормализации
    }

    return result  # Возвращаем данные для тестирования

def validate_compatibility(
    data: dict,
    checkpoint: dict
) -> None:
    if data["x_keys"] != checkpoint["x_keys"]:
        raise ValueError("Input features mismatch")
    if data["methods"] != checkpoint["methods"]:
        raise ValueError("Normalization methods mismatch")
    if data["stats"] != checkpoint["stats"]:
        raise ValueError("Normalization statistics mismatch")
    if data["X"].shape[1] != checkpoint["model_config"]["input_size"]:
        raise ValueError("Input size mismatch")
    if data["Y"].shape[1] != checkpoint["model_config"]["output_size"]:
        raise ValueError("Output size mismatch")

def run_inference(
    model: AirfoilNet,
    X: Tensor,
    batch_size: int
) -> Tensor:
    dataset = TensorDataset(X)  # Формируем датасет входных данных

    loader = DataLoader(
        dataset,
        batch_size=batch_size,  # Размер пакета
        shuffle=False,  # Сохраняем исходный порядок наблюдений
        drop_last=False  # Не отбрасываем последний неполный пакет
    )
    predictions = []  # Хранилище предсказаний
    for (X_batch,) in tqdm(loader, desc="Inference"):
        prediction = predict(model, X_batch)
        predictions.append(prediction.cpu())

    result = torch.cat(predictions, dim=0)  # Объединяем пакеты по строкам

    if result.shape[0] != X.shape[0]:
        raise ValueError("Prediction count mismatch")

    if not torch.isfinite(result).all():
        raise ValueError("Non-finite predictions")

    return result  # Нормализованные предсказания

def denormalize_results(
    Y: Tensor,
    y_keys: list[str],
    stats: dict
) -> dict[str, Tensor]:
    if Y.ndim != 2 or Y.shape[1] != len(y_keys):
        raise ValueError("Output dimensions mismatch")
    data = {}  # Словарь нормализованных коэффициентов

    for i, key in enumerate(y_keys):
        data[key] = Y[:, i:i+1].to(torch.float64)

    result = inverse_normalize(
        data,
        stats,
        section="targets"  # Статистика выходных признаков
    )

    for key, values in result.items():
        if not torch.isfinite(values).all():
            raise ValueError(f"Non-finite values: {key}")

    return result  # Денормализованные коэффициенты

def main():
    with TEST_CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)  # Преобразуем JSON в словарь

    device = config["device"]  # Получаем настройку устройства

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)  # Создаём объект устройства

    print("Device:", device)

    data = load_test_data()  # Загружаем тестовую выборку

    checkpoint_path = ROOT_DIR / config["checkpoint_path"]

    checkpoint = load_checkpoint(checkpoint_path)  # Загружаем контрольную точку

    validate_compatibility(data, checkpoint)

    print("Compatibility: OK")

    model = load_model(checkpoint, device)  # Восстанавливаем обученную сеть

    print(model)  # Выводим архитектуру модели
    print("Checkpoint epoch:", checkpoint["epoch"])

    predictions_normalized = run_inference(
        model,
        data["X"],
        config["batch_size"]
    )

    if predictions_normalized.shape != data["Y"].shape:
        raise ValueError("Prediction shape mismatch")
    targets = denormalize_results(
        data["Y"],
        data["y_keys"],
        checkpoint["stats"]
    )

    predictions = denormalize_results(
    predictions_normalized,
    data["y_keys"],
    checkpoint["stats"]
    )

    save_dir = None  # По умолчанию графики не сохраняются

    if config["save_plots"]:
        save_dir = checkpoint_path.parent / "test"
    
    metadata = data["metadata"]

    errors = evaluate(
    targets=targets,
    predictions=predictions,
    thresholds=config["thresholds"],
    groups=metadata["group"],
    reynolds=metadata["Re"],
    alpha=metadata["alpha"],
    save_dir=save_dir,
    show_plots=config["show_plots"],
    histogram_bins=config["histogram_bins"]
    )
    



if __name__ == "__main__":
    main()


