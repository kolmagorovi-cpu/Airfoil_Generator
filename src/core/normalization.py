import numpy as np

import torch

from pathlib import Path  # Работа с путями
from tempfile import TemporaryDirectory  # Временная папка для тестового JSON

import json

from pathlib import Path  # Работа с путями к файлам
ROOT_DIR = Path(__file__).resolve().parents[2]  # Корневая папка проекта
STATS_PATH = ROOT_DIR / "data" / "normalization_stats.json"  # Путь к статистике

methods = {
    "CST": "robust",
    "Re": "log_robust",
    "alpha": "robust",
    "CL": "robust",
    "CD": "log_robust",
    "CM": "robust"
}

def fit_feature_stats(data, method):

    # Преобразуем массив в тензор
    x = torch.as_tensor(data, dtype=torch.float64)

    # Проверяем размерность и наличие данных
    if x.ndim != 2 or x.numel() == 0:
        raise ValueError("Ожидается непустой массив (N, F)")

    # Проверяем отсутствие NaN и бесконечности
    if not torch.isfinite(x).all():
        raise ValueError("Обнаружены неконечные значения")
    
    # Выбираем метод нормализации
    if method == "log_robust":

        # Проверяем допустимость логарифмирования
        if torch.any(x <= 0):
            raise ValueError("Значения должны быть положительными")

        x = torch.log(x)  # Натуральный логарифм

    elif method != "robust":
        raise ValueError(f"Неизвестный метод: {method}")

    # Задаём уровни квантилей
    q = torch.tensor([0.25, 0.5, 0.75], dtype=x.dtype)

    # Рассчитываем квантили каждого столбца
    q25, median, q75 = torch.quantile(x, q, dim=0)

    # Рассчитываем межквартильный размах
    iqr = q75 - q25

    # Заменяем нулевые масштабы единицами
    iqr = torch.where(iqr > 0, iqr, 1.0)

    # Возвращаем статистику признака
    return {
        "median": median.item() if median.numel() == 1 else median.tolist(),
        "iqr": iqr.item() if iqr.numel() == 1 else iqr.tolist(),
        "transform": method
    }

def fit_stats(inputs, targets, methods):

    stats = {
        "inputs": {},   # Статистика входных признаков
        "targets": {}   # Статистика целевых признаков
    }

    # Рассчитываем статистику входных признаков
    for name, data in inputs.items():
        stats["inputs"][name] = fit_feature_stats(
            data, methods[name]
        )

    # Рассчитываем статистику целевых признаков
    for name, data in targets.items():
        stats["targets"][name] = fit_feature_stats(
            data, methods[name]
        )

    return stats  # Возвращаем статистику всех признаков

def save_stats(stats, path):
    path = Path(path)  # Преобразуем строку или Path к объекту Path
    path.parent.mkdir(parents=True, exist_ok=True)  # Создаём папку назначения, если её ещё нет

    with path.open("w", encoding="utf-8") as file:  # Открываем файл для записи
        json.dump(stats, file, indent=4, ensure_ascii=False)  # Сохраняем словарь в JSON

def load_stats(path):  # Принимаем путь к файлу статистики
    path = Path(path)  # Преобразуем путь в объект pathlib.Path
    with path.open("r", encoding="utf-8") as file:  # Открываем файл для чтения
        stats = json.load(file)  # Преобразуем JSON в словарь Python

    return stats  # Возвращаем загруженный словарь статистики

def normalize(data: dict[str, torch.Tensor],
              stats: dict,
              section: str | None = None):
    result = {}  # Словарь для нормализованных тензоров
    for name, x in data.items():
        if section is not None:  # Раздел указан явно
            if section not in ("inputs", "targets"):  # Проверяем допустимость раздела
                raise ValueError(f"Неизвестный раздел: {section}")
            parameters = stats[section][name]  # Получаем статистику указанного раздела

        elif name in stats["inputs"]:  # Сначала проверяем входные признаки
            parameters = stats["inputs"][name]  # Входы имеют приоритет

        elif name in stats["targets"]:  # Если среди входов признака нет
            parameters = stats["targets"][name]  # Используем статистику выходов

        else:
            raise KeyError(f"Статистика для признака '{name}' не найдена")

        method = parameters["transform"]  # Получаем метод нормализации признака
        median = torch.as_tensor(parameters["median"], dtype=x.dtype, device=x.device)  # Медиана признака
        iqr = torch.as_tensor(parameters["iqr"], dtype=x.dtype, device=x.device)  # Межквартильный размах
        if method == "log_robust":  # Для параметров с логарифмической нормализацией
            x = torch.log(x)  # Вычисляем натуральный логарифм
        elif method != "robust":  # Проверяем остальные методы
            raise ValueError(f"Неизвестный метод нормализации: {method}")
        x_norm = (x - median) / iqr  # Робастная нормализация признака
        result[name] = x_norm  # Сохраняем нормализованный тензор под именем признака

    return result  # Возвращаем словарь всех нормализованных тензоров

def inverse_normalize(data: dict[str, torch.Tensor],
                      stats: dict,
                      section: str | None = None):
    result = {}  # Словарь восстановленных значений

    for name, x in data.items():  # Перебираем признаки и их нормализованные тензоры
        if section is not None:  # Раздел указан явно
            if section not in ("inputs", "targets"):  # Проверяем допустимость раздела
                raise ValueError(f"Неизвестный раздел: {section}")
            parameters = stats[section][name]  # Получаем статистику указанного раздела

        elif name in stats["inputs"]:  # Сначала проверяем входные признаки
            parameters = stats["inputs"][name]  # Входы имеют приоритет

        elif name in stats["targets"]:  # Если среди входов признака нет
            parameters = stats["targets"][name]  # Используем статистику выходов

        else:
            raise KeyError(f"Статистика для признака '{name}' не найдена")

        method = parameters["transform"]  # Метод нормализации

        median = torch.as_tensor(
            parameters["median"], dtype=x.dtype, device=x.device
        )  # Медиана признака

        iqr = torch.as_tensor(
            parameters["iqr"], dtype=x.dtype, device=x.device
        )  # Межквартильный размах
        value = x * iqr + median  # Восстанавливаем значение до робастной нормализации
        if method == "log_robust":  # Проверяем наличие логарифмического преобразования
            value = torch.exp(value)  # Восстанавливаем исходное положительное значение
        elif method != "robust":  # Проверяем допустимость метода
            raise ValueError(f"Неизвестный метод нормализации: {method}")
        result[name] = value  # Сохраняем восстановленный тензор
    return result  # Возвращаем словарь восстановленных значений

def main():



    cst_train = np.arange(90, dtype=np.float64).reshape(5, 18) / 1000  # 5 геометрий, 18 CST
    flow_train = np.column_stack((np.geomspace(1e5, 1e6, 10), np.linspace(-5, 9, 10)))  # 10 режимов
    targets_train = np.column_stack((  # 10 наборов аэродинамических коэффициентов
        np.linspace(-0.2, 1.0, 10),  # CL
        np.linspace(0.008, 0.05, 10),  # CD
        np.linspace(-0.12, 0.02, 10)  # CM
    ))

    inputs = {
    "CST": cst_train,            # Все 18 коэффициентов
    "Re": flow_train[:, 0:1],    # Первый столбец
    "alpha": flow_train[:, 1:2]  # Второй столбец
    }

    targets = {
    "CL": targets_train[:, 0:1],  # Первый столбец
    "CD": targets_train[:, 1:2],  # Второй столбец
    "CM": targets_train[:, 2:3]   # Третий столбец
    }

    # Рассчитываем статистику всех признаков
    stats = fit_stats(inputs, targets, methods)

    assert len(stats["inputs"]["CST"]["median"]) == 18  # Проверяем количество медиан CST
    assert len(stats["inputs"]["CST"]["iqr"]) == 18  # Проверяем количество IQR CST
    assert stats["inputs"]["Re"]["transform"] == "log_robust"  # Проверяем метод Re
    assert stats["targets"]["CD"]["transform"] == "log_robust"  # Проверяем метод CD

    print("fit_stats: OK")  # Проверки статистики пройдены
    data = {
        "CST": torch.tensor(cst_train[:2], dtype=torch.float64, requires_grad=True),  # (2,18)
        "Re": torch.tensor(flow_train[:2, 0:1], dtype=torch.float64, requires_grad=True),  # (2,1)
        "alpha": torch.tensor(flow_train[:2, 1:2], dtype=torch.float64, requires_grad=True),  # (2,1)
        "CL": torch.tensor(targets_train[:2, 0:1], dtype=torch.float64, requires_grad=True),  # (2,1)
        "CD": torch.tensor(targets_train[:2, 1:2], dtype=torch.float64, requires_grad=True),  # (2,1)
        "CM": torch.tensor(targets_train[:2, 2:3], dtype=torch.float64, requires_grad=True)  # (2,1)
    }

    normalized = normalize(data, stats)  # Нормализуем все шесть признаков

    assert normalized.keys() == data.keys()  # Проверяем сохранение названий признаков

    for name in data:  # Проверяем каждый нормализованный тензор
        assert normalized[name].shape == data[name].shape  # Размерность не должна измениться
        assert torch.isfinite(normalized[name]).all()  # Не должно быть NaN или бесконечности

    print("normalize: OK")  # Нормализация прошла проверки

    loss = sum(value.sum() for value in normalized.values())  # Скалярная сумма результатов
    loss.backward()  # Вычисляем градиенты по исходным тензорам

    for name, tensor in data.items():  # Проверяем все исходные признаки
        assert tensor.grad is not None, f"Нет градиента: {name}"  # Градиент должен существовать
        assert torch.isfinite(tensor.grad).all(), f"Некорректный градиент: {name}"  # Градиент должен быть конечным

    print("Autograd: OK")  # Градиенты вычислены

    re_iqr = stats["inputs"]["Re"]["iqr"]  # Получаем IQR логарифмов Re
    expected_grad = 1 / (data["Re"].detach() * re_iqr)  # Аналитическая производная

    torch.testing.assert_close(data["Re"].grad, expected_grad)  # Сравниваем с градиентом PyTorch

    with TemporaryDirectory() as temp_dir:  # Создаём временную директорию
        path = Path(temp_dir) / "normalization" / "stats.json"  # Путь к тестовому файлу
        save_stats(stats, path)  # Сохраняем статистику
        loaded_stats = load_stats(path)  # Загружаем статистику обратно

        assert loaded_stats == stats  # Сравниваем исходный и загруженный словари

    print("JSON: OK")  # Сохранение и загрузка работают

    normalized = normalize(data, stats)  # Прямое преобразование
    restored = inverse_normalize(normalized, stats)  # Обратное преобразование
    for name in data:  # Перебираем исходные признаки
        torch.testing.assert_close(
            restored[name], data[name], rtol=1e-10, atol=1e-12
        )  # Сравниваем восстановленные значения с исходными

    z = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)  # Нормализованный CD
    cd = inverse_normalize({"CD": z}, stats, section="targets")["CD"]  # Обратное преобразование
    gradient = torch.autograd.grad(cd.sum(), z)[0]  # Производная CD по нормализованному CD
    expected = cd.detach() * stats["targets"]["CD"]["iqr"]  # Аналитическая производная

    torch.testing.assert_close(gradient, expected)  # Проверяем совпадение

    print("inverse autograd: OK")  # Проверка градиента успешна

if __name__ == "__main__":  # Выполняем проверки только при непосредственном запуске файла
    main()  # Запускаем тестирование