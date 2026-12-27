import json      # Чтение JSON-файлов
import zipfile   # Работа с архивом датасета
import os        # Атомарная замена архива
import shutil    # Копирование содержимого архива блоками
from copy import copy  # Копирование описания ZIP-записи
from tempfile import NamedTemporaryFile  # Временный архив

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
        records = []  # Список профилей и номеров групп текущей выборки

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


#Нужно лучше разобраться в функции ниже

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
                # Проверяем диапазон до преобразования в int8
                if type(group_id) is not int or not 0 <= group_id <= 127:
                    raise ValueError(f"{name}: недопустимый номер группы {group_id}")

                profile = load_profile(archive, name)

                # Получаем список расчётных режимов
                samples = get_value(profile, sample_keys)
                if not samples:
                    raise ValueError(f"{name}: отсутствуют расчётные случаи")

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
                sample_metadata["group"], dtype=torch.int8
            )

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

def validate_datasets(datasets, stats, x_keys, y_keys, max_profiles=None,
                      samples_per_split=10):
    """Проверяем структуру выборок и происхождение выбранных строк X и Y."""
    if samples_per_split < 2:
        raise ValueError("samples_per_split должен быть не меньше 2")

    # Определяем ожидаемую ширину тензоров из статистики признаков
    def feature_width(keys, section):
        return sum(torch.as_tensor(stats[section][key]["median"]).numel()
                   for key in keys)

    widths = {"X": feature_width(x_keys, "inputs"),
              "Y": feature_width(y_keys, "targets")}
    expected_dtypes = {"group": torch.int8, "sample_index": torch.int32,
                       "Re": torch.float64, "alpha": torch.float64}
    splits = load_split(SPLIT_PATH)
    rng = np.random.default_rng(42)  # Воспроизводимый выбор строк для проверки
    all_keys = list(dict.fromkeys(x_keys + y_keys))

    if set(datasets) != set(splits):
        raise ValueError("Набор выборок не соответствует split.json")

    with zipfile.ZipFile(DATASET_PATH, "r") as archive:
        feature_metadata = load_feature_map(archive)
        feature_map = feature_metadata["features"]
        sample_keys = feature_metadata["sample_keys"]

        for split_name, data in datasets.items():
            print(f"\n{split_name}")
            X, Y = data["X"], data["Y"]
            N = X.shape[0]
            if N == 0:
                raise ValueError(f"{split_name}: пустая выборка")

            # Проверяем форму, тип и конечность входов и целей
            for key in ("X", "Y"):
                tensor = data[key]
                if tensor.shape != (N, widths[key]) or tensor.dtype != torch.float32:
                    raise ValueError(f"{split_name}: неверная форма или тип {key}")
                finite = torch.isfinite(tensor).all().item()
                if not finite:
                    raise ValueError(f"{split_name}: NaN или Inf в {key}")
                print(f"  {key}: {tuple(tensor.shape)}, {tensor.dtype}, finite={finite}")

            metadata = data["metadata"]
            names = metadata["profile_name"]
            if not isinstance(names, list) or len(names) != N or not all(
                isinstance(name, str) and name for name in names
            ):
                raise ValueError(f"{split_name}: некорректный profile_name")

            print(f"  metadata.profile_name: ({N},), list[str]")
            for key, dtype in expected_dtypes.items():
                values = metadata[key]
                if (not isinstance(values, torch.Tensor)
                        or values.shape != (N,) or values.dtype != dtype):
                    raise ValueError(f"{split_name}: неверная форма или тип metadata.{key}")
                if not torch.isfinite(values).all().item():
                    raise ValueError(f"{split_name}: NaN или Inf в metadata.{key}")
                print(f"  metadata.{key}: {tuple(values.shape)}, {values.dtype}")

            if (metadata["sample_index"] < 0).any().item():
                raise ValueError(f"{split_name}: отрицательный sample_index")
            if (metadata["Re"] <= 0).any().item():
                raise ValueError(f"{split_name}: неположительное Re")

            # Сверяем набор и порядок профилей, а также номера групп со split.json
            records = splits[split_name]
            if max_profiles is not None:
                records = records[:max_profiles]
            expected_groups = {record["name"]: record["group"] for record in records}
            if list(dict.fromkeys(names)) != list(expected_groups):
                raise ValueError(f"{split_name}: состав или порядок профилей не совпадает")
            expected = torch.tensor([expected_groups[name] for name in names],
                                    dtype=torch.int8)
            if not torch.equal(metadata["group"], expected):
                raise ValueError(f"{split_name}: номера групп не совпадают со split.json")

            # Выбираем первую и последнюю строки и несколько случайных без повторений
            count = min(samples_per_split, N)
            indices = {0, N - 1}
            if count > len(indices):
                indices.update(rng.choice(N - 2, count - 2, replace=False) + 1)

            for i in sorted(indices):
                name = names[i]
                sample_index = metadata["sample_index"][i].item()
                profile = load_profile(archive, name)
                samples = get_value(profile, sample_keys)
                if not 0 <= sample_index < len(samples):
                    raise ValueError(f"{split_name}[{i}]: sample_index вне диапазона")
                sample = samples[sample_index]
                for key in ("Re", "alpha"):
                    if metadata[key][i].item() != float(sample[key]):
                        raise ValueError(f"{split_name}[{i}]: metadata.{key} не совпадает")

                # Независимо извлекаем исходные X и Y из указанного расчётного случая
                features = extract_features(profile, sample, all_keys, feature_map)
                for key, keys, section in (("X", x_keys, "inputs"),
                                           ("Y", y_keys, "targets")):
                    raw = {k: torch.tensor([features[k]], dtype=torch.float64)
                           for k in keys}
                    normalized = normalize(raw, stats, section=section)
                    expected_row = torch.cat([normalized[k] for k in keys], dim=1)
                    expected_row = expected_row.to(torch.float32)[0]
                    try:
                        torch.testing.assert_close(data[key][i], expected_row,
                                                   rtol=1e-6, atol=1e-7)
                    except AssertionError as exc:
                        raise ValueError(f"{split_name}[{i}]: {key} не совпадает "
                                         f"с исходным расчётом {name}[{sample_index}]") from exc

            print(f"  Профилей: {len(expected_groups)}; наблюдений: {N}")
            print(f"  Проверка происхождения X/Y: {len(indices)}/{len(indices)} OK")


def validate_serialization(prepared):
    """Проверяем сохранение и загрузку пробного набора без изменения архива."""
    with BytesIO() as buffer:
        torch.save(prepared, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=True)

    for key in ("stats", "x_keys", "y_keys", "methods"):
        if restored[key] != prepared[key]:
            raise ValueError(f"Ошибка сериализации: {key}")
    if set(restored["datasets"]) != set(prepared["datasets"]):
        raise ValueError("Ошибка сериализации: состав выборок")
    for split_name, data in prepared["datasets"].items():
        loaded = restored["datasets"][split_name]
        for key in ("X", "Y"):
            torch.testing.assert_close(data[key], loaded[key], rtol=0, atol=0)
        for key, values in data["metadata"].items():
            if isinstance(values, torch.Tensor):
                torch.testing.assert_close(values, loaded["metadata"][key], rtol=0, atol=0)
            elif values != loaded["metadata"][key]:
                raise ValueError(f"{split_name}: ошибка сериализации metadata.{key}")
    print("\nПроверка torch.save / torch.load: OK")


def replace_prepared_dataset(prepared):
    """Заменяем prepared_dataset.pt, сохраняя остальные записи ZIP."""
    # Временный архив размещаем рядом с исходным, на том же диске.
    with NamedTemporaryFile(dir=DATASET_PATH.parent, suffix=".zip",
                            delete=False) as temporary:
        temp_path = Path(temporary.name)

    try:
        with zipfile.ZipFile(DATASET_PATH, "r") as source, \
                zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED,
                                compresslevel=6, allowZip64=True) as target:
            target.comment = source.comment  # Сохраняем комментарий архива
            for info in tqdm(source.infolist(), desc="Обновление ZIP"):
                if info.filename == PREPARED_NAME:
                    continue  # Исключаем все старые записи подготовленного датасета

                # Копируем остальные записи блоками, не загружая их целиком в память.
                with source.open(info, "r") as reader, \
                        target.open(copy(info), "w",
                                    force_zip64=info.file_size >= zipfile.ZIP64_LIMIT) as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)

            # Записываем новый датасет под прежним именем без промежуточного буфера.
            with target.open(PREPARED_NAME, "w", force_zip64=True) as writer:
                torch.save(prepared, writer)

        # Проверяем, что подготовленный датасет присутствует ровно один раз.
        with zipfile.ZipFile(temp_path, "r") as archive:
            if archive.namelist().count(PREPARED_NAME) != 1:
                raise ValueError("Ошибка записи подготовленного датасета")

        # Заменяем исходный архив только после завершения записи и закрытия файлов.
        os.replace(temp_path, DATASET_PATH)
    finally:
        # При ошибке записи или замены исходный архив остаётся на месте.
        temp_path.unlink(missing_ok=True)


def dataloader(x_keys, y_keys, methods, max_profiles=None):

    # Загружаем исходные данные
    datasets = load_data(x_keys, y_keys, max_profiles)

    # Нормализуем выборки
    datasets, stats = normalize_data(datasets, methods)

    # Объединяем признаки в итоговые тензоры
    datasets = assemble_tensors(datasets, x_keys, y_keys)

    # Проверяем все выборки перед сохранением
    validate_datasets(datasets, stats, x_keys, y_keys, max_profiles)
    prepared = {
        "datasets": datasets,
        "stats": stats,
        "x_keys": x_keys,
        "y_keys": y_keys,
        "methods": methods
    }

    # В пробном режиме проверяем сериализацию, не изменяя существующий архив
    if max_profiles is not None:
        validate_serialization(prepared)

    # Полная сборка: заменяем старую запись, сохраняя прежнее имя.
    if max_profiles is None:
        replace_prepared_dataset(prepared)
        save_stats(stats, STATS_PATH)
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

    # Полная сборка с заменой существующего prepared_dataset.pt.
    # Для пробного запуска без записи установи max_profiles=3.
    dataloader(x_keys, y_keys, methods)


if __name__ == "__main__":
    main()
