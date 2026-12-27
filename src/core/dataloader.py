import json      # Чтение JSON-файлов
import zipfile   # Работа с архивом датасета

from io import BytesIO  # Бинарный буфер в оперативной памяти

from pathlib import Path  # Работа с путями к файлам

import numpy as np  # Формирование числовых массивов
import torch        # Создание и объединение тензоров

from tqdm import tqdm  # Индикатор загрузки профилей

from normalization import (
    fit_stats,   # Расчёт статистики нормализации
    normalize,   # Нормализация данных
    save_stats   # Сохранение статистики
)

# Корневая директория проекта
ROOT_DIR = Path(__file__).resolve().parents[2]

# Путь к архиву датасета
DATASET_PATH = ROOT_DIR / "ML" / "datasets" / "xfoil dataset" / "dataset.zip"

# Путь к распределению профилей по выборкам
SPLIT_PATH = ROOT_DIR / "data" / "split.json"

# Путь сохранения статистики нормализации
STATS_PATH = ROOT_DIR / "data" / "normalization_stats.json"

# Путь к подготовленному датасету PREPARED_PATH = DATASET_PATH.parent / "prepared_dataset.pt"

# Имя подготовленного датасета внутри ZIP
PREPARED_NAME = "prepared_dataset.pt"

def load_split(path):
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)  # Читаем содержимое split.json

    result = {}  # Словарь выборок

    for split_name, profiles in data.items():
        records = []  # Список названий профилей текущей выборки

        for profile in profiles:
           records.append({
                "name": profile["name"],    # Название профиля
                "group": profile["group"]   # Номер геометрической группы
            })

        result[split_name] = records  # Сохраняем список профилей

    return result

def load_profile(archive, name):
    filename = f"{name}.json"  # Формируем имя файла профиля

    with archive.open(filename, "r") as file:
        data = json.load(file)  # Преобразуем JSON в словарь

    return data  # Возвращаем данные профиля

def load_feature_map(archive):
    # Открываем файл описания внутри архива
    with archive.open("feature_map.txt", "r") as file:
        metadata = json.load(file)  # Преобразуем JSON в словарь

    return metadata  # Возвращаем описание датасета

def get_value(data, keys):
    for key in keys:       # Перебираем ключи и индексы
        data = data[key]  # Переходим на следующий уровень вложенности

    return data  # Возвращаем найденное значение

def extract_features(profile, sample, keys, feature_map):
    features = {}  # Словарь извлечённых признаков

    sources = {
        "profile": profile,
        "sample": sample
    }  # Источники данных

    for key in keys:  # Перебираем запрошенные признаки

        # Получаем источник и последовательности ключей
        source, key_lists = feature_map[key]

        values = []  # Значения текущего признака

        for key_list in key_lists:

            # Извлекаем значение из соответствующего источника
            value = get_value(sources[source], key_list)

            if isinstance(value, list):
                values.extend(value)  # Добавляем элементы списка
            else:
                values.append(value)  # Добавляем отдельное число

        features[key] = values  # Сохраняем значения признака

    return features

def load_data(x_keys, y_keys, max_profiles=None):
    splits = load_split(SPLIT_PATH)  # Получаем выборки
    datasets = {}  # Результаты загрузки

    # Объединяем названия входных и выходных признаков без дубликатов
    all_keys = list(dict.fromkeys(x_keys + y_keys))
    with zipfile.ZipFile(DATASET_PATH, "r") as archive:
        metadata = load_feature_map(archive)
        feature_map = metadata["features"]
        sample_keys = metadata["sample_keys"]

        # Определяем признаки, относящиеся ко всему профилю
        profile_keys = [
            key for key in all_keys
            if feature_map[key][0] == "profile"
        ]
        for split_name, profiles in splits.items():

            # Ограничиваем количество профилей при тестировании
            if max_profiles is not None:
                profiles = profiles[:max_profiles]

            # Накопление массивов всех признаков
            blocks = {key: [] for key in all_keys}
            
            sample_metadata = {
                "profile_name": [],  # Название профиля
                "sample_index": [],  # Индекс расчётного случая
                "group": [],         # Геометрическая группа
                "Re": [],            # Исходное число Рейнольдса
                "alpha": []          # Исходный угол атаки
            }

            # Геометрические признаки без повторений по режимам
            profile_features = {key: [] for key in profile_keys}
            for record in tqdm(profiles, desc=split_name):

                name = record["name"]  # Название профиля
                group_id = record["group"]  # Номер группы

                profile = load_profile(archive, name)

                # Получаем список расчётных режимов
                samples = get_value(profile, sample_keys)

                # Создаём временное хранилище признаков профиля
                rows = {key: [] for key in all_keys}



                for sample_index, sample in enumerate(samples):

                    # Извлекаем все запрошенные признаки
                    features = extract_features(
                        profile, sample, all_keys, feature_map
                    )

                    # Накапливаем строки будущих массивов
                    for key in all_keys:
                        rows[key].append(features[key])

                    # Сохраняем происхождение текущего наблюдения
                    sample_metadata["profile_name"].append(name)
                    sample_metadata["sample_index"].append(sample_index)
                    sample_metadata["group"].append(group_id)

                    # Сохраняем исходные параметры течения
                    sample_metadata["Re"].append(sample["Re"])
                    sample_metadata["alpha"].append(sample["alpha"])

                for key in all_keys:

                    # Преобразуем списки в числовые массивы
                    array = np.asarray(rows[key], dtype=np.float64)

                    # Сохраняем массив текущего профиля
                    blocks[key].append(array)

                for key in profile_keys:

                    # Сохраняем геометрические признаки один раз
                    profile_features[key].append(rows[key][0])
            
            # Объединяем массивы всех профилей по строкам
            arrays = {
                key: np.concatenate(blocks[key], axis=0)
                for key in all_keys
            }

            sample_metadata["group"] = torch.tensor(
            sample_metadata["group"], dtype=torch.int8)

            sample_metadata["sample_index"] = torch.tensor(
                sample_metadata["sample_index"], 
                dtype=torch.int32
            )

            sample_metadata["Re"] = torch.tensor(
                sample_metadata["Re"], dtype=torch.float64)

            sample_metadata["alpha"] = torch.tensor(
                sample_metadata["alpha"], dtype=torch.float64)

            # Сохраняем сформированную выборку
            datasets[split_name] = {
                "X": {key: arrays[key] for key in x_keys},
                "Y": {key: arrays[key] for key in y_keys},
                "metadata": sample_metadata,

                "profile_features": {
                    key: np.asarray(values, dtype=np.float64)
                    for key, values in profile_features.items()
                }
            }
        return datasets  # Возвращаем сформированные выборки

def normalize_data(datasets, methods):

    train = datasets["train"]  # Обучающая выборка

    inputs = {}   # Данные для расчёта статистики X
    targets = {}  # Данные для расчёта статистики Y
    
    for key, array in train["X"].items():

        # Выбираем геометрические признаки без повторений,
        # если они присутствуют в profile_features
        inputs[key] = train["profile_features"].get(key, array)

    for key, array in train["Y"].items():

        # Аналогично обрабатываем целевые признаки
        targets[key] = train["profile_features"].get(key, array)

        # Рассчитываем статистику исключительно по Train
    stats = fit_stats(inputs, targets, methods)

    # Словарь нормализованных выборок
    result = {}
    
    for split_name, data in datasets.items():

        # Преобразуем входные массивы в тензоры
        X = {
            key: torch.as_tensor(array, dtype=torch.float64)
            for key, array in data["X"].items()
        }

        # Преобразуем целевые массивы в тензоры
        Y = {
            key: torch.as_tensor(array, dtype=torch.float64)
            for key, array in data["Y"].items()
        }

                # Нормализуем входные признаки
        X = normalize(X, stats, section="inputs")

        # Нормализуем целевые признаки
        Y = normalize(Y, stats, section="targets")

        # Сохраняем нормализованную выборку
        result[split_name] = {
            "X": X,
            "Y": Y,
            "metadata": data["metadata"]  # Передаём без нормализации
        }
    return result, stats  # Возвращаем выборки и статистику

def assemble_tensors(datasets, x_keys, y_keys):

    result = {}  # Словарь готовых выборок

    for split_name, data in datasets.items():

        # Объединяем входные признаки по столбцам
        X = torch.cat(
            [data["X"][key] for key in x_keys],
            dim=1
        ).to(torch.float32)

        # Объединяем целевые признаки по столбцам
        Y = torch.cat(
            [data["Y"][key] for key in y_keys],
            dim=1
        ).to(torch.float32)

        # Сохраняем сформированные тензоры
        result[split_name] = {
            "X": X,
            "Y": Y,
            "metadata": data["metadata"]  # Сохраняем метаданные
        }

    return result

def dataloader(x_keys, y_keys, methods, max_profiles=None):

        # Проверяем наличие ранее подготовленного датасета
    if max_profiles is None:
        with zipfile.ZipFile(DATASET_PATH, "r") as archive:

            if PREPARED_NAME in archive.namelist():
                raise FileExistsError("Датасет уже подготовлен")
            
    # Загружаем исходные данные
    datasets = load_data(x_keys, y_keys, max_profiles)

    # Нормализуем выборки
    datasets, stats = normalize_data(datasets, methods)

    # Объединяем признаки в итоговые тензоры
    datasets = assemble_tensors(datasets, x_keys, y_keys)

    # Сохраняем результаты полной обработки
    if max_profiles is None:

        # Сохраняем статистику нормализации
        save_stats(stats, STATS_PATH)

        # Создаём бинарный буфер
        with BytesIO() as buffer:

            # Сохраняем тензоры и метаданные в буфер
            torch.save({
                "datasets": datasets,
                "stats": stats,
                "x_keys": x_keys,
                "y_keys": y_keys,
                "methods": methods
            }, buffer)

            # Открываем архив в режиме дополнения
            with zipfile.ZipFile(DATASET_PATH, "a") as archive:

                # Исключаем создание дубликатов
                if "prepared_dataset.pt" in archive.namelist():
                    raise FileExistsError("Датасет уже подготовлен")

                # Записываем буфер в архив со сжатием
                archive.writestr(
                    "prepared_dataset.pt",
                    buffer.getvalue(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=6
                )

        print(f"Датасет сохранён: {DATASET_PATH}/{PREPARED_NAME}")

    return datasets

def load_prepared_dataset():

    # Открываем архив датасета
    with zipfile.ZipFile(DATASET_PATH, "r") as archive:

        # Читаем подготовленный датасет в бинарный буфер
        with BytesIO(archive.read(PREPARED_NAME)) as buffer:

            # Восстанавливаем тензоры и метаданные
            prepared = torch.load(
                buffer,
                map_location="cpu",
                weights_only=True
            )

    return prepared  # Возвращаем подготовленный датасет

def main():
    x_keys = ["CST", "Re", "alpha"]
    y_keys = ["CL", "CD", "CM"]

    methods = {
        "CST": "robust",
        "Re": "log_robust",
        "alpha": "robust",
        "CL": "robust",
        "CD": "log_robust",
        "CM": "robust"
    }

    # Запускаем полный пайплайн подготовки данных
    datasets = dataloader(x_keys, y_keys, methods, max_profiles=3)

    # Проверяем размерности и конечность значений
    for split_name, data in datasets.items():

        print(f"\n{split_name}")

        for key in ("X", "Y"):
            
            tensor = data[key]  # Получаем только тензоры

            N = data["X"].shape[0]  # Количество наблюдений

            assert data["Y"].shape[0] == N

            for key, values in data["metadata"].items():
                assert len(values) == N, f"Metadata mismatch: {key}"
                print(key, len(values))

            # Выводим размерность, тип и конечность значений
            print(
                key,
                tensor.shape,
                tensor.dtype,
                torch.isfinite(tensor).all().item()
            )

if __name__ == "__main__":
    main()