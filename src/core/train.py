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

from tqdm import tqdm  # Индикатор процесса обучения

from datetime import datetime  # Дата и время запуска
from time import perf_counter  # Измерение продолжительности обучения

import matplotlib.pyplot as plt  # Построение графиков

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

OPTIMIZERS = {
    "sgd": optim.SGD,      # Стохастический градиентный спуск
    "adam": optim.Adam,    # Адаптивный оптимизатор
    "adamw": optim.AdamW   # Adam с отделённым weight decay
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


def create_optimizer(model, optimizer_config):
        # Получаем название оптимизатора
    name = optimizer_config["name"]
    # Получаем соответствующий класс
    optimizer_class = OPTIMIZERS[name]
        # Извлекаем аргументы оптимизатора
    parameters = {
        key: value
        for key, value in optimizer_config.items()
        if key != "name"
    }
        # Связываем оптимизатор с параметрами модели
    return optimizer_class(
        model.parameters(),
        **parameters
    )

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()  # Активируем режим обучения
    total_loss = 0.0  # Накопленная ошибка
    total_samples = 0  # Количество обработанных наблюдений
    progress = tqdm(loader, desc="Training")

    for X, Y in progress:

        # Перемещаем данные на вычислительное устройство
        X = X.to(device)
        Y = Y.to(device)
        # Удаляем градиенты предыдущей итерации
        optimizer.zero_grad(set_to_none=True)
        # Получаем предсказания нейронной сети
        prediction = model(X)
        # Рассчитываем функцию потерь
        loss = criterion(prediction, Y)
                # Вычисляем градиенты функции потерь
        loss.backward()
                # Обновляем параметры нейронной сети
        optimizer.step()

                # Фактическое количество наблюдений в пакете
        batch_size = X.shape[0]

        # Накапливаем ошибку с учётом размера пакета
        total_loss += loss.item() * batch_size

        # Накапливаем количество наблюдений
        total_samples += batch_size

                # Отображаем текущую и накопленную ошибки
        progress.set_postfix(
            loss=loss.item(),
            mean_loss=total_loss / total_samples
        )
        # Возвращаем среднюю ошибку за эпоху
    return total_loss / total_samples

def evaluate(model, loader, criterion, device):
    model.eval()  # Переводим модель в режим оценки
    total_loss = 0.0  # Накопленная ошибка
    total_samples = 0  # Количество наблюдений
    with torch.no_grad():  # Отключаем построение графа градиентов
        progress = tqdm(loader, desc="Evaluation")
        for X, Y in progress:

            # Перемещаем данные на вычислительное устройство
            X = X.to(device)
            Y = Y.to(device)

            # Получаем предсказания модели
            prediction = model(X)

            # Рассчитываем функцию потерь
            loss = criterion(prediction, Y)
            # Получаем фактический размер пакета
            batch_size = X.shape[0]
            # Накапливаем взвешенную ошибку
            total_loss += loss.item() * batch_size
            # Накапливаем количество наблюдений
            total_samples += batch_size

            # Отображаем текущую и среднюю ошибки
            progress.set_postfix(
                loss=loss.item(),
                mean_loss=total_loss / total_samples
            )
    return total_loss / total_samples

def save_checkpoint(
    path, model, optimizer, epoch,
    train_loss, validation_loss,
    model_config, train_config, prepared
):
    # Преобразуем путь в объект Path
    path = Path(path)
    # Создаём директорию для сохранения результатов
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,

        # Параметры нейронной сети
        "model_state_dict": model.state_dict(),

        # Состояние оптимизатора
        "optimizer_state_dict": optimizer.state_dict(),

        # Результаты обучения
        "train_loss": train_loss,
        "validation_loss": validation_loss,

        # Конфигурации
        "model_config": model_config,
        "train_config": train_config,

        # Метаданные датасета
        "stats": prepared["stats"],
        "x_keys": prepared["x_keys"],
        "y_keys": prepared["y_keys"],
        "methods": prepared["methods"]
    }
        # Сохраняем контрольную точку
    torch.save(checkpoint, path)
    print("Checkpoint saved:", path)

def update_training_plots(fig, axes, history):
    # Извлекаем данные из истории обучения
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["validation_loss"] for row in history]
    times = [row["time"] for row in history]
    
    ax_loss, ax_time = axes  # Распаковываем массив осей
    ax_loss.clear()  # Очищаем график ошибок
    ax_time.clear()  # Очищаем график времени

        # Строим кривые обучения и валидации
    ax_loss.plot(epochs, train_losses, marker="o", label="Train")
    ax_loss.plot(epochs, val_losses, marker="o", label="Validation")

    ax_loss.set_title("Learning curves")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_yscale("log")  # Логарифмический масштаб
    ax_loss.grid(True, which="both", alpha=0.3)
    ax_loss.legend()

        # Строим график продолжительности эпох
    ax_time.plot(epochs, times, marker="o")

    ax_time.set_title("Epoch duration")
    ax_time.set_xlabel("Epoch")
    ax_time.set_ylabel("Time, s")
    ax_time.grid(True, alpha=0.3)

    # Запрашиваем перерисовку графиков
    fig.canvas.draw_idle()

    # Обрабатываем события графического интерфейса
    if plt.fignum_exists(fig.number):
        plt.pause(0.01)

def train(
    model,
    loaders,
    criterion,
    optimizer,
    device,
    model_config,
    train_config,
    prepared
):
        # Формируем уникальное название эксперимента
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

    # Создаём директорию эксперимента
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    print("Run directory:", run_dir)

    epochs = train_config["epochs"]  # Количество эпох

    history = []  # История обучения

    best_loss = float("inf")  # Минимальная валидационная ошибка
    best_epoch = 0  # Номер лучшей эпохи

    plt.ion()  # Включаем интерактивный режим

    # Создаём окно с двумя координатными системами
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        layout="constrained"
    )

    plt.show(block=False)  # Показываем окно без блокировки
    plt.pause(0.01)  # Выполняем первоначальную отрисовку

    for epoch in range(1, epochs + 1):

        print(f"\nEpoch {epoch}/{epochs}")

        start_time = perf_counter()  # Начало измерения времени

        # Выполняем одну эпоху обучения
        train_loss = train_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            device
        )

        # Оцениваем модель на валидационной выборке
        validation_loss = evaluate(
            model,
            loaders["validation"],
            criterion,
            device
        )

        # Рассчитываем продолжительность обучения и валидации
        elapsed_time = perf_counter() - start_time

        # Добавляем результаты завершённой эпохи
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "time": elapsed_time
        })

                # Общие параметры сохраняемой контрольной точки
        checkpoint_args = {
            "model": model,
            "optimizer": optimizer,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "model_config": model_config,
            "train_config": train_config,
            "prepared": prepared
        }

        # Сохраняем состояние последней завершённой эпохи
        save_checkpoint(
            path=run_dir / "last.pt",
            **checkpoint_args
        )

        # Проверяем улучшение валидационной ошибки
        if validation_loss < best_loss:

            best_loss = validation_loss
            best_epoch = epoch

            # Сохраняем лучшую модель
            save_checkpoint(
                path=run_dir / "best.pt",
                **checkpoint_args
            )

        # Записываем историю всех завершённых эпох
        with (run_dir / "history.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(history, file, indent=4)

                # Обновляем графики завершённых эпох
        update_training_plots(fig, axes, history)

        print(f"Train loss: {train_loss:.8f}")
        print(f"Validation loss: {validation_loss:.8f}")
        print(f"Best loss: {best_loss:.8f}")
        print(f"Best epoch: {best_epoch}")
        print(f"Time: {elapsed_time:.2f} s")
    
    print("\nTraining completed")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_loss)

        # Сохраняем итоговые графики эксперимента
    fig.savefig(
        run_dir / "learning_curves.png",
        dpi=300
    )

    plt.ioff()  # Отключаем интерактивный режим
    plt.show(block=True)  # Оставляем окно открытым

    return run_dir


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

        # Создаём оптимизатор
    optimizer = create_optimizer(
        model,
        train_config["optimizer"]
    )

    print("Optimizer:", optimizer)

    # Запускаем полный цикл обучения
    run_dir = train(
        model,
        loaders,
        criterion,
        optimizer,
        device,
        model_config,
        train_config,
        prepared
    )

        



if __name__ == "__main__":
    main()



        