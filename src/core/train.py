import json  # Чтение конфигураций
from pathlib import Path  # Работа с путями

import torch  # Тензоры и вычисления
from torch import nn  # Функции потерь
from torch import optim  # Оптимизаторы

from torch.utils.data import TensorDataset, DataLoader

from model import AirfoilNet  # Архитектура модели
from dataloader import load_prepared_dataset  # Готовые выборки

import random       # Генератор случайных чисел Python
import numpy as np  # Генератор случайных чисел NumPy


# Корневая директория проекта
ROOT_DIR = Path(__file__).resolve().parents[2]

# Конфигурация архитектуры
MODEL_CONFIG_PATH = ROOT_DIR / "ML" / "configs" / "model.json"

# Конфигурация обучения
TRAIN_CONFIG_PATH = ROOT_DIR / "ML" / "configs" / "train.json"

# Директория результатов обучения
RUNS_DIR = ROOT_DIR / "ML" / "runs"

LOSSES = {
    "mse": nn.MSELoss,      # Среднеквадратичная ошибка
    "mae": nn.L1Loss,       # Средняя абсолютная ошибка
    "huber": nn.HuberLoss   # Функция потерь Хьюбера
}

def load_config(path):
    path = Path(path)  # Преобразуем путь в объект Path
    if not path.is_file():
        raise FileNotFoundError(f"Конфигурация не найдена: {path}")
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)  # Преобразуем JSON в объект Python   
    if not isinstance(config, dict):
        raise TypeError("Конфигурация должна быть словарём")
    return config  # Возвращаем словарь конфигурации

def setup_seed(seed):

    random.seed(seed)       # Генератор Python
    np.random.seed(seed)    # Генератор NumPy
    torch.manual_seed(seed) # Генераторы PyTorch на CPU и CUDA

def setup_device(device):

    # Автоматически выбираем вычислительное устройство
    if device == "auto":

        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    # Преобразуем строку в объект torch.device
    return torch.device(device)

def create_loaders(datasets, batch_size):

    loaders = {}  # Словарь загрузчиков выборок
    for split_name, data in datasets.items():

        # Объединяем входные и целевые тензоры
        dataset = TensorDataset(data["X"], data["Y"])
        
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split_name == "train")
        )
    return loaders  # Возвращаем загрузчики всех выборок

def create_model(model_config, device):
    # Создаём нейронную сеть согласно конфигурации
    model = AirfoilNet(model_config)
    # Перемещаем параметры модели на выбранное устройство
    model = model.to(device)

    return model  # Возвращаем экземпляр модели

def create_loss(loss_config):
    # Получаем название функции потерь
    name = loss_config["name"]
    # Получаем соответствующий класс PyTorch
    loss_class = LOSSES[name]

    # Получаем дополнительные параметры функции потерь
    parameters = {
        key: value
        for key, value in loss_config.items()
        if key != "name"
    }

    # Создаём функцию потерь с заданными параметрами
    return loss_class(**parameters)

def main():
    # Загружаем конфигурацию архитектуры
    model_config = load_config(MODEL_CONFIG_PATH)

    # Загружаем конфигурацию обучения
    train_config = load_config(TRAIN_CONFIG_PATH)

    print("Model:", model_config)
    print("Train:", train_config)

    # Выбираем устройство согласно конфигурации
    device = setup_device(train_config["device"])

    print("Device:", device)

    # Инициализируем генераторы случайных чисел
    setup_seed(train_config["seed"])

    print("Seed:", train_config["seed"])

    # Загружаем подготовленный датасет из ZIP
    prepared = load_prepared_dataset()

    # Получаем три нормализованные выборки
    datasets = prepared["datasets"]

    # Создаём пакетные загрузчики
    loaders = create_loaders(
        datasets,
        train_config["batch_size"]
    )

    for name, loader in loaders.items():

        print(f"\n{name}")

        # Количество наблюдений
        print("Samples:", len(loader.dataset))

        # Количество пакетов
        print("Batches:", len(loader))

        # Получаем первый пакет
        X, Y = next(iter(loader))

        print("X:", X.shape)
        print("Y:", Y.shape)

    
    # Создаём нейронную сеть
    model = create_model(model_config, device)

    print(model)

    # Рассчитываем количество обучаемых параметров
    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameters)

    # Получаем пакет валидационных данных
    X, Y = next(iter(loaders["validation"]))

    # Перемещаем входные данные на устройство модели
    X = X.to(device)

    # Переводим модель в режим оценки
    model.eval()

    # Выполняем прямой проход без вычисления градиентов
    with torch.no_grad():
        prediction = model(X)

    print("Prediction:", prediction.shape)
    print("Target:", Y.shape)
    print("Finite:", torch.isfinite(prediction).all().item())

    # Создаём функцию потерь
    criterion = create_loss(train_config["loss"])
    print("Loss function:", criterion)

    # Перемещаем целевые значения на устройство модели
    Y = Y.to(device)

    # Рассчитываем ошибку предсказания
    loss = criterion(prediction, Y)

    print("Loss:", loss.item())


if __name__ == "__main__":
    main()



        