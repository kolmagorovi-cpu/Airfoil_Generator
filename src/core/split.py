"""Стратифицированное разделение датасета по геометриям профилей.

Модуль содержит только структуру функций. Реализация будет добавляться по блокам.
"""

# Работа с файлами и контрольными суммами.
import hashlib
import json
from pathlib import Path
from time import monotonic


# Работа с таблицей геометрий.
import pandas as pd

# Стратифицированное разделение выборок.
from sklearn.model_selection import train_test_split


# Границы геометрических групп, зафиксированные по анализу датасета.
THICKNESS_BOUNDS = (0.084344, 0.148738)
POSITION_BOUND = 0.30625
RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "ML" / "datasets" / "xfoil dataset" / "dataset.zip"
GEOMETRY_PATH = DATASET_PATH.parent / "tables" / "geometry.parquet"
SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "geometry_split.json"

def geometry_grouping(geometry_df: pd.DataFrame) -> pd.DataFrame:
    # Создаём независимую копию таблицы геометрий
    df = geometry_df.copy()
    # Границы категорий максимальной толщины
    thickness_bins = [-float("inf"), 0.084344, 0.148738, float("inf")]

    # Распределяем профили на три категории по толщине
    thickness_group = pd.cut(
        df["max_thickness"],
        bins=thickness_bins,
        labels=[0, 1, 2],
        right=False
    ).astype(int)

    # Границы категорий положения максимальной толщины
    position_bins = [-float("inf"), 0.30625, float("inf")]

    # Распределяем профили на две категории по положению толщины
    position_group = pd.cut(
        df["max_thickness_x"],
        bins=position_bins,
        labels=[0, 1],
        right=False
    ).astype(int)

    # Вычисляем итоговую геометрическую группу
    df["group"] = 2 * thickness_group + position_group

    return df


def create_split(geometry_df: pd.DataFrame, random_state: int = 42) -> dict:
    # Создаём копию таблицы, сортируем профили по имени
    # и сбрасываем индексы строк
    df = geometry_df.copy().sort_values(
        by="name"
    ).reset_index(drop=True)

    # Разделяем профили на обучающую (80%) и временную (20%) выборки
    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["group"],
        random_state=random_state,
        shuffle=True
    )

    # Второе разделение: 50% validation, 50% test от временной выборки
    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["group"],
        random_state=random_state,
        shuffle=True
    )

    # Формируем словарь со списками имён профилей
    splits = {
        "train": train_df["name"].tolist(),
        "validation": validation_df["name"].tolist(),
        "test": test_df["name"].tolist()
    }

    return splits # Временно возвращаем DataFrame


def validate_split(splits: dict, geometry_df: pd.DataFrame) -> None:
    # Названия выборок и ожидаемые доли
    ratios = {
        "train": 0.8,
        "validation": 0.1,
        "test": 0.1
    }

    # Все имена профилей исходного датасета
    all_names = set(geometry_df["name"])

    # Проверяем уникальность имён в исходной таблице
    if len(all_names) != len(geometry_df):
        raise ValueError("Исходная таблица содержит повторяющиеся имена")

    # Проверяем наличие всех трёх выборок
    if set(splits) != set(ratios):
        raise ValueError("Некорректный набор выборок")

    # Преобразуем списки имён в множества
    train = set(splits["train"])
    validation = set(splits["validation"])
    test = set(splits["test"])

    # Проверяем отсутствие повторений внутри каждой выборки
    for name, profiles in splits.items():
        if len(profiles) != len(set(profiles)):
            raise ValueError(f"Повторяющиеся профили в {name}")

    # Проверяем отсутствие пересечений между выборками
    if train & validation:
        raise ValueError("Пересечение train и validation")

    if train & test:
        raise ValueError("Пересечение train и test")

    if validation & test:
        raise ValueError("Пересечение validation и test")

    # Проверяем полноту распределения
    distributed = train | validation | test

    if distributed != all_names:
        missing = all_names - distributed
        extra = distributed - all_names

        raise ValueError(
            f"Некорректное распределение: "
            f"пропущено {len(missing)}, лишних {len(extra)}"
        )

    # Проверяем соотношение 80/10/10
    total = len(all_names)

    for name, ratio in ratios.items():
        actual = len(splits[name])
        expected = total * ratio

        # Допуск в один профиль из-за округления
        if abs(actual - expected) > 1:
            raise ValueError(
                f"Неверный размер {name}: "
                f"получено {actual}, ожидается около {expected:.1f}"
            )

    # Создаём соответствие: имя профиля -> номер группы
    profile_groups = dict(zip(
        geometry_df["name"],
        geometry_df["group"]
    ))

    # Проверяем наличие всех шести групп в исходной таблице
    expected_groups = set(range(6))

    if set(profile_groups.values()) != expected_groups:
        raise ValueError("В исходных данных представлены не все 6 групп")

    # Проверяем представительство групп в каждой выборке
    for name, profiles in splits.items():

        # Номера групп профилей текущей выборки
        groups = [profile_groups[p] for p in profiles]

        if set(groups) != expected_groups:
            raise ValueError(
                f"В выборке {name} представлены не все 6 групп"
            )

        # Проверяем сохранение пропорций геометрических групп
        for group in range(6):

            # Количество профилей группы в исходном датасете
            original_count = sum(
                g == group for g in profile_groups.values()
            )

            # Фактическое количество в текущей выборке
            actual_count = groups.count(group)

            # Ожидаемое количество по доле выборки
            expected_count = original_count * ratios[name]

            # Допуск в два профиля из-за округления при стратификации
            if abs(actual_count - expected_count) > 2:
                raise ValueError(
                    f"Нарушена стратификация: "
                    f"выборка {name}, группа {group}. "
                    f"Получено {actual_count}, "
                    f"ожидается около {expected_count:.1f}"
                )

    print("Проверка разделения успешно завершена")
    print(f"Train:      {len(train)} профилей")
    print(f"Validation: {len(validation)} профилей")
    print(f"Test:       {len(test)} профилей")


def dataset_checksum(dataset_path: Path) -> str:
    # Создаём объект для вычисления SHA-256
    sha256 = hashlib.sha256()

    try:
        # Открываем файл в бинарном режиме
        with dataset_path.open("rb") as file:
            total_bytes = dataset_path.stat().st_size
            processed_bytes = 0
            last_report = monotonic()
            print("Вычисление SHA-256 датасета: 0%", flush=True)

            # Читаем файл блоками по 1 МБ
            while chunk := file.read(1024 * 1024):

                # Добавляем прочитанный блок в расчёт хеша
                sha256.update(chunk)
                processed_bytes += len(chunk)
                now = monotonic()
                if now - last_report >= 2:
                    percent = processed_bytes / total_bytes * 100 if total_bytes else 100
                    print(f"Вычисление SHA-256 датасета: {percent:.1f}%", flush=True)
                    last_report = now

            print("Вычисление SHA-256 датасета: 100% — готово", flush=True)

    except OSError as e:
        raise OSError(
            f"Ошибка чтения датасета {dataset_path}: {e}"
        ) from e

    # Возвращаем контрольную сумму в шестнадцатеричном формате
    return sha256.hexdigest()


def save_split(
    splits: dict,
    geometry_df: pd.DataFrame,
    split_path: Path,
    checksum: str,
    random_state: int = 42
) -> None:
    # Создаём каталог для сохранения результатов разделения
    split_path.parent.mkdir(parents=True, exist_ok=True)

# Формируем соответствие имени профиля его геометрической группе
    groups = {
        name: int(group)
        for name, group in zip(geometry_df["name"], geometry_df["group"])
    }

    # Формируем словарь для сохранения в JSON
    data = {
        "dataset_checksum": checksum,
        "random_state": random_state,
        "ratios": {
            "train": 0.8,
            "validation": 0.1,
            "test": 0.1
        },
        "thickness_bounds": list(THICKNESS_BOUNDS),
        "position_bound": POSITION_BOUND,
        "groups": groups,
        "train": splits["train"],
        "validation": splits["validation"],
        "test": splits["test"]
    }

    # Сохраняем результаты разделения в JSON

    try:
        # Открываем файл для записи в кодировке UTF-8
        with split_path.open("x", encoding="utf-8") as file:

            # Записываем словарь в JSON с форматированием
            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

    except (OSError, TypeError) as e:
        raise RuntimeError(
            f"Ошибка сохранения разделения в {split_path}: {e}"
        ) from e



def load_split(split_path: Path, checksum: str) -> dict:
    # Открываем файл с сохранённым разделением
    with split_path.open("r", encoding="utf-8") as file:

        # Преобразуем содержимое JSON в словарь Python
        data = json.load(file)

    # Получаем контрольную сумму сохранённого датасета
    saved_checksum = data.get("dataset_checksum")

    # Сравниваем контрольные суммы
    if saved_checksum != checksum:
        raise ValueError(
            f"Контрольная сумма датасета не совпадает. "
            f"Сохранённая: {saved_checksum}, текущая: {checksum}"
        )

    return data


def get_split(
    geometry_df: pd.DataFrame,
    dataset_path: Path,
    split_path: Path = SPLIT_PATH,
    random_state: int = RANDOM_STATE,
) -> dict[str, list[str]]:
    """Загрузить готовое разделение или создать и сохранить новое."""

    try:
        # Распределяем профили по шести геометрическим группам
        print("Группировка профилей...", flush=True)
        grouped_df = geometry_grouping(geometry_df)

        # Вычисляем контрольную сумму исходного датасета
        checksum = dataset_checksum(dataset_path)

        # Проверяем наличие ранее сохранённого разделения
        split_exists = split_path.exists()

        if split_exists:
            # Загружаем существующее разделение
            print("Загрузка сохранённого разделения...", flush=True)
            saved_data = load_split(split_path, checksum)
            splits = {
                name: saved_data[name]
                for name in ("train", "validation", "test")
            }

        else:
            # Создаём новое стратифицированное разделение
            print("Создание разделения 80/10/10...", flush=True)
            splits = create_split(
                grouped_df,
                random_state=random_state
            )

        # Проверяем корректность полученного разделения
        print("Проверка разделения...", flush=True)
        validate_split(splits, grouped_df)

        # Сохраняем разделение, только если оно создано впервые
        if not split_exists:
            print("Сохранение разделения...", flush=True)
            save_split(
                splits,
                grouped_df,
                split_path,
                checksum,
                random_state=random_state
            )

        # Возвращаем списки профилей
        return splits

    except (OSError, ValueError, KeyError, TypeError) as e:
        raise RuntimeError(
            f"Ошибка подготовки разделения датасета: {e}"
        ) from e


def main() -> None:
    """Загрузить геометрии и выполнить разделение без аргументов командной строки."""
    print(f"Чтение таблицы геометрий: {GEOMETRY_PATH}", flush=True)
    geometry_df = pd.read_parquet(
        GEOMETRY_PATH,
        columns=["name", "max_thickness", "max_thickness_x"],
    )
    print(f"Загружено профилей: {len(geometry_df)}", flush=True)
    splits = get_split(
        geometry_df=geometry_df,
        dataset_path=DATASET_PATH,
        split_path=SPLIT_PATH,
        random_state=RANDOM_STATE,
    )
    print(f"Всего профилей: {len(geometry_df)}")
    print(f"Train: {len(splits['train'])}")
    print(f"Validation: {len(splits['validation'])}")
    print(f"Test: {len(splits['test'])}")
    print(f"Файл разделения: {SPLIT_PATH}")
    print("Готово.", flush=True)


if __name__ == "__main__":
    main()
