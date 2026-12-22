import numpy as np

import torch

from pathlib import Path  # Работа с путями
from tempfile import TemporaryDirectory  # Временная папка для тестового JSON

import json

ROOT_DIR = Path(__file__).resolve().parents[2]  # Корневая папка проекта
STATS_PATH = ROOT_DIR / "data" / "normalization_stats.json"  # Путь к статистике



def fit_stats(cst_train, flow_train, targets_train):
    """Рассчитывает статистику робастной нормализации по Train.

    Для каждого признака вычисляет медиану и IQR.
    Для Re и CD предварительно применяется натуральный логарифм.

    Аргументы:
        cst_train: массив NumPy (G, 18), уникальные геометрии.
        flow_train: массив NumPy (N, 2), столбцы Re, alpha.
        targets_train: массив NumPy (N, 3), столбцы CL, CD, CM.

    Возвращает:
        dict: медианы, IQR и методы преобразования признаков.

    При нулевом IQR масштаб заменяется единицей.
    Исходные массивы не изменяются.
    """
    cst = torch.as_tensor(cst_train, dtype=torch.float64)
    if cst.ndim != 2 or cst.shape[1] != 18:
        raise ValueError("Ожидается массив CST размерности (G, 18)")
    flow = torch.as_tensor(flow_train, dtype=torch.float64)
    if flow.ndim != 2 or flow.shape[1] != 2:
        raise ValueError("flow должен иметь размерность (N, 2)")
    targets = torch.as_tensor(targets_train, dtype=torch.float64)
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("targets должен иметь размерность (N, 3)")
    if min(cst.shape[0], flow.shape[0], targets.shape[0]) == 0:
        raise ValueError("Обучающие массивы не должны быть пустыми")
    if flow.shape[0] != targets.shape[0]:
        raise ValueError("Количество режимов и результатов не совпадает")
    for name, tensor in (("CST", cst), ("flow", flow), ("targets", targets)):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name}: обнаружены неконечные значения")
    
    """
    - torch.tensor() — создаёт новый тензор PyTorch.
    - [0.25, 0.5, 0.75] — три значения квантилей.
    - dtype=cst.dtype — использует тот же тип данных, что и у cst, то есть float64.
    """
    q = torch.tensor([0.25, 0.5, 0.75], dtype=cst.dtype)  # Квантили 25%, 50%, 75%
    cst_q25, cst_median, cst_q75 = torch.quantile(cst, q, dim=0)  # Квантили по каждому коэффициенту CST
    #Поскольку cst имеет размерность (G, 18), функция возвращает тензор (3, 18).
    cst_iqr = cst_q75 - cst_q25  # Межквартильный размах каждого из 18 коэффициентов
    #статистика CST рассчитана.

    if torch.any(flow[:, 0] <= 0):  # Проверяем допустимость логарифмирования Re
        raise ValueError("Re должен быть положительным")
    re_log = torch.log(flow[:, 0])  # Натуральные логарифмы чисел Рейнольдса
    re_q25, re_median, re_q75 = torch.quantile(re_log, q)  # Три квантиля ln(Re)
    re_iqr = re_q75 - re_q25  # Межквартильный размах ln(Re)

    alpha_q25, alpha_median, alpha_q75 = torch.quantile(flow[:, 1], q)  # Квантили углов атаки
    alpha_iqr = alpha_q75 - alpha_q25  # Межквартильный размах углов атаки

    cl_q25, cl_median, cl_q75 = torch.quantile(targets[:, 0], q)  # Квантили CL 
    cl_iqr = cl_q75 - cl_q25  # Межквартильный размах CL

    if torch.any(targets[:, 1] <= 0):  # Проверяем допустимость логарифмирования CD
        raise ValueError("CD должен быть положительным")
    cd_log = torch.log(targets[:, 1])  # Логарифмируем CD
    cd_q25, cd_median, cd_q75 = torch.quantile(cd_log, q)  # Квантили ln(CD)
    cd_iqr = cd_q75 - cd_q25  # Межквартильный размах ln(CD)

    cm_q25, cm_median, cm_q75 = torch.quantile(targets[:, 2], q)  # Квантили CM
    cm_iqr = cm_q75 - cm_q25  # Межквартильный размах CM

    """
    Если какой-либо признак имеет нулевой межквартильный размах, 
    последующая нормализация приведёт к делению на ноль.
    torch.where(condition, x, y) возвращает x, если условие истинно, иначе y.
    Мы заменяем нулевые масштабы единицами. 
    При этом медианы остаются неизменными.
    """
    cst_iqr = torch.where(cst_iqr > 0, cst_iqr, 1.0)  # IQR коэффициентов CST
    re_iqr = torch.where(re_iqr > 0, re_iqr, 1.0)  # IQR логарифмов Re
    alpha_iqr = torch.where(alpha_iqr > 0, alpha_iqr, 1.0)  # IQR углов атаки
    cl_iqr = torch.where(cl_iqr > 0, cl_iqr, 1.0)  # IQR коэффициентов cl
    cd_iqr = torch.where(cd_iqr > 0, cd_iqr, 1.0)  # IQR коэффициентов cd
    cm_iqr = torch.where(cm_iqr > 0, cm_iqr, 1.0)  # IQR коэффициентов cm

    stats = {
        "inputs": {},   # Статистика входных параметров
        "targets": {}   # Статистика аэродинамических коэффициентов
        }
    stats["inputs"]["CST"] = {
        "median": cst_median.tolist(),  # Медианы 18 коэффициентов
        "iqr": cst_iqr.tolist(),        # IQR 18 коэффициентов
        "transform": "robust"           # Метод нормализации
        }

    stats["inputs"]["Re"] = {
        "median": re_median.item(),  # Медиана ln(Re)
        "iqr": re_iqr.item(),        # IQR ln(Re)
        "transform": "log_robust"    # Логарифмическая робастная нормализация
        }

    stats["inputs"]["alpha"] = {
        "median": alpha_median.item(),  # Медиана углов атаки
        "iqr": alpha_iqr.item(),        # IQR углов атаки
        "transform": "robust"           # Без логарифмирования
        }

    stats["targets"]["CL"] = {
        "median": cl_median.item(),  # Медиана коэффициента подъёмной силы
        "iqr": cl_iqr.item(),        # IQR коэффициента подъёмной силы
        "transform": "robust"        # Робастная нормализация
        }

    stats["targets"]["CD"] = {
        "median": cd_median.item(),  # Медиана ln(CD)
        "iqr": cd_iqr.item(),        # IQR ln(CD)
        "transform": "log_robust"    # Логарифмирование и робастная нормализация
        }

    stats["targets"]["CM"] = {
        "median": cm_median.item(),  # Медиана коэффициента момента
        "iqr": cm_iqr.item(),        # IQR коэффициента момента
        "transform": "robust"        # Без логарифмирования
        }

    """
        {
        "inputs": {
            "CST": {
            "median": [
                0.12, 0.18, 0.24, 0.31,
                0.28, 0.21, 0.15, 0.08,
                -0.10, -0.16, -0.22, -0.27,
                -0.24, -0.19, -0.12, -0.05,
                0.06, 0.002
            ],
            "iqr": [
                0.08, 0.11, 0.15, 0.19,
                0.21, 0.24, 0.28, 0.31,
                0.07, 0.10, 0.14, 0.17,
                0.19, 0.22, 0.25, 0.29,
                0.04, 0.001
            ],
            "transform": "robust"
            },
            "Re": {
            "median": 13.12,
            "iqr": 1.61,
            "transform": "log_robust"
            },
            "alpha": {
            "median": 2.5,
            "iqr": 6.0,
            "transform": "robust"
            }
        },
        "targets": {
            "CL": {
            "median": 0.58,
            "iqr": 0.72,
            "transform": "robust"
            },
            "CD": {
            "median": -4.42,
            "iqr": 0.65,
            "transform": "log_robust"
            },
            "CM": {
            "median": -0.06,
            "iqr": 0.07,
            "transform": "robust"
            }
        }
        }
    """

    return stats  # Возвращаем рассчитанную статистику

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
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name}: ожидается torch.Tensor")
        if not x.is_floating_point():
            raise TypeError(f"{name}: требуется вещественный тензор")
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError(f"{name}: ожидается непустой тензор (B, F)")
        if not torch.isfinite(x).all():
            raise ValueError(f"{name}: обнаружены неконечные значения")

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
        if median.ndim > 1 or iqr.shape != median.shape or median.numel() != x.shape[1]:
            raise ValueError(f"{name}: размерность статистики не соответствует данным")
        if not torch.isfinite(median).all() or not torch.isfinite(iqr).all():
            raise ValueError(f"{name}: статистика содержит NaN или inf")
        if torch.any(iqr <= 0):
            raise ValueError(f"{name}: IQR должен быть положительным")

        if method == "log_robust":  # Для параметров с логарифмической нормализацией
            if torch.any(x <= 0):
                raise ValueError(f"{name}: значения должны быть положительными")
            x = torch.log(x)  # Вычисляем натуральный логарифм
        elif method != "robust":  # Проверяем остальные методы
            raise ValueError(f"Неизвестный метод нормализации: {method}")
        x_norm = (x - median) / iqr  # Робастная нормализация признака
        if not torch.isfinite(x_norm).all():
            raise ValueError(f"{name}: нормализация дала неконечные значения")
        result[name] = x_norm  # Сохраняем нормализованный тензор под именем признака

    return result  # Возвращаем словарь всех нормализованных тензоров

def inverse_normalize(data: dict[str, torch.Tensor],
                      stats: dict,
                      section: str | None = None):
    """Восстанавливает исходные значения, сохраняя граф вычисления градиентов."""
    result = {}  # Словарь для восстановленных тензоров
    for name, x in data.items():
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name}: ожидается torch.Tensor")
        if not x.is_floating_point():
            raise TypeError(f"{name}: требуется вещественный тензор")
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError(f"{name}: ожидается непустой тензор (B, F)")
        if not torch.isfinite(x).all():
            raise ValueError(f"{name}: обнаружены неконечные значения")

        if section is not None:  # Раздел указан явно
            if section not in ("inputs", "targets"):
                raise ValueError(f"Неизвестный раздел: {section}")
            parameters = stats[section][name]
        elif name in stats["inputs"]:  # Входы имеют приоритет
            parameters = stats["inputs"][name]
        elif name in stats["targets"]:
            parameters = stats["targets"][name]
        else:
            raise KeyError(f"Статистика для признака '{name}' не найдена")

        method = parameters["transform"]
        median = torch.as_tensor(parameters["median"], dtype=x.dtype, device=x.device)
        iqr = torch.as_tensor(parameters["iqr"], dtype=x.dtype, device=x.device)
        if median.ndim > 1 or iqr.shape != median.shape or median.numel() != x.shape[1]:
            raise ValueError(f"{name}: размерность статистики не соответствует данным")
        if not torch.isfinite(median).all() or not torch.isfinite(iqr).all():
            raise ValueError(f"{name}: статистика содержит NaN или inf")
        if torch.any(iqr <= 0):
            raise ValueError(f"{name}: IQR должен быть положительным")

        value = x * iqr + median  # Обратная робастная нормализация
        if method == "log_robust":
            value = torch.exp(value)  # Возвращаемся из логарифмического пространства
        elif method != "robust":
            raise ValueError(f"Неизвестный метод нормализации: {method}")
        if not torch.isfinite(value).all():
            raise ValueError(
                f"{name}: обратное преобразование дало неконечные значения"
            )
        result[name] = value

    return result


def main():
    cst_train = np.arange(90, dtype=np.float64).reshape(5, 18) / 1000  # 5 геометрий, 18 CST
    flow_train = np.column_stack((np.geomspace(1e5, 1e6, 10), np.linspace(-5, 9, 10)))  # 10 режимов
    targets_train = np.column_stack((  # 10 наборов аэродинамических коэффициентов
        np.linspace(-0.2, 1.0, 10),  # CL
        np.linspace(0.008, 0.05, 10),  # CD
        np.linspace(-0.12, 0.02, 10)  # CM
    ))

    stats = fit_stats(cst_train, flow_train, targets_train)  # Рассчитываем статистику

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

    inverse_data = {
        name: value.detach().clone().requires_grad_(True)
        for name, value in normalized.items()
    }  # Создаём независимые тензоры для проверки обратных градиентов
    restored = inverse_normalize(inverse_data, loaded_stats)
    for name in data:
        torch.testing.assert_close(
            restored[name], data[name], rtol=1e-10, atol=1e-12
        )
    print("inverse_normalize: OK")  # Проверка восстановления успешно пройдена

    sum(value.sum() for value in restored.values()).backward()
    for name, tensor in inverse_data.items():
        assert tensor.grad is not None, f"Нет обратного градиента: {name}"
        assert torch.isfinite(tensor.grad).all(), f"Некорректный обратный градиент: {name}"
        parameters = stats["inputs"].get(name, stats["targets"].get(name))
        iqr = torch.as_tensor(parameters["iqr"], dtype=tensor.dtype)
        expected_grad = torch.ones_like(tensor) * iqr
        if parameters["transform"] == "log_robust":
            expected_grad = restored[name].detach() * iqr
        torch.testing.assert_close(tensor.grad, expected_grad)
    print("inverse autograd: OK")  # Обратные градиенты совпадают с аналитическими

    for transform in (normalize, inverse_normalize):
        try:
            transform({"CST": torch.ones(2, 1)}, stats)
        except ValueError:
            pass  # Несоответствие числа признаков обнаружено
        else:
            raise AssertionError("Неверное число CST не было отклонено")

        try:
            transform({"CST": torch.ones(2, 18, dtype=torch.int64)}, stats)
        except TypeError:
            pass  # Целочисленный тензор отклонён
        else:
            raise AssertionError("Целочисленный тензор не был отклонён")

    try:
        normalize({"CD": torch.tensor([[-0.01]])}, stats)
    except ValueError:
        pass  # Некорректный CD отклонён до логарифмирования
    else:
        raise AssertionError("Отрицательный CD не был отклонён")
    print("Негативные тесты: OK")

if __name__ == "__main__":  # Выполняем проверки только при непосредственном запуске файла
    main()  # Запускаем тестирование
