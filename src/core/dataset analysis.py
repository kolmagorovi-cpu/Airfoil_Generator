"""Подготовка датасета XFOIL и запуск статистического анализа.

Запуск из корня проекта:
    python src/core/dataset_analysis.py
    python src/core/dataset_analysis.py --from-tables
    python src/core/dataset_analysis.py --no-plots

Исходный ZIP не изменяется. Координаты и пограничный слой не включаются
в таблицы: для текущего статистического модуля достаточно трёх наборов.
"""

# Стандартные библиотеки
import argparse                    # Параметры запуска программы
import json                        # Чтение JSON, сохранение метаданных таблиц
import math                        # Проверка конечности отдельных чисел
from pathlib import Path           # Работа с путями
import zipfile                     # Чтение ZIP без распаковки на диск

# Обработка данных
import numpy as np                 # Проверка NaN и Inf в числовых столбцах
import pandas as pd                # Формирование, проверка и сохранение таблиц
from tqdm import tqdm              # Индикатор прогресса

# Поддержка запуска файла напрямую и запуска через python -m src.core.dataset_analysis.
# Названия признаков импортируем из модуля статистики, чтобы не дублировать схему.
if __package__:
    from .dataset_statistics import (
        GEOMETRY_COLUMNS, AERO_COLUMNS, CST_COLUMNS,
        dataset_statistics, save_statistics, visualization,
    )
else:
    from dataset_statistics import (
        GEOMETRY_COLUMNS, AERO_COLUMNS, CST_COLUMNS,
        dataset_statistics, save_statistics, visualization,
    )

# ==================== ЗАДАНИЕ ПУТЕЙ ====================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "ML" / "datasets" / "xfoil dataset"
zip_path = DATASET_DIR / "dataset.zip"
ERRORS_PATH = DATASET_DIR / "errors.txt"
TABLES_DIR = DATASET_DIR / "tables"
PLOTS_DIR = DATASET_DIR / "plots"

# Полная схема каждой таблицы: name плюс числовые признаки.
TABLE_COLUMNS = {
    "geometry": ["name", *GEOMETRY_COLUMNS],
    "aerodynamics": ["name", *AERO_COLUMNS],
    "cst": ["name", *CST_COLUMNS],
}
# Изменить версию при несовместимом изменении структуры/правил подготовки.
CACHE_VERSION = 1


# ==================== РЕГИСТРАЦИЯ ОШИБОК ====================


def write_errors(errors, path=ERRORS_PATH):
    """Дописывает список сообщений в файл, по одному на строку."""
    if errors:
        with Path(path).open("a", encoding="utf-8") as f:
            for error in errors:
                f.write(str(error) + "\n")


# ==================== ЧТЕНИЕ ДАТАСЕТА ====================


def reader(zip_path, read_errors):
    """Генератор: возвращает (имя профиля, содержимое JSON).

    Ошибки отдельных файлов накапливаются в read_errors; остальные читаются.
    Ошибка открытия всего ZIP передаётся вызывающей функции.
    """
    with zipfile.ZipFile(zip_path, "r") as archive:
        # Список ZipInfo позволяет читать даже записи с одинаковым путём в ZIP.
        files = [entry for entry in archive.infolist()
                 if not entry.is_dir() and entry.filename.lower().endswith(".json")]
        for entry in tqdm(files, desc="Чтение и подготовка профилей", unit="профиль"):
            name = Path(entry.filename).stem
            try:
                with archive.open(entry) as f:
                    data = json.load(f)
            except (json.JSONDecodeError, UnicodeError, zipfile.BadZipFile,
                    OSError, RuntimeError, EOFError, NotImplementedError) as exc:
                read_errors.append(f"ОШИБКА: {entry.filename} - чтение JSON: {exc}")
                continue
            # В памяти находится один исходный JSON, а не весь архив.
            yield name, data


# ==================== ВАЛИДАЦИЯ ИСХОДНЫХ ДАННЫХ ====================


def _finite_number(value):
    """JSON-число, не bool, не строка, не NaN и не +/-Inf."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validator(name, data):
    """Возвращает (valid, errors); профиль проверяется до накопления строк."""
    # Вспомогательная функция формирует единообразный результат ошибки.
    def fail(message):
        return False, [f"ОШИБКА: {name} - {message}"]

    if not isinstance(data, dict):
        return fail("Некорректный тип основного объекта JSON")

    # Сначала проверяем наличие и тип обязательных разделов.
    required_types = {"name": str, "coordinates": dict, "cst": dict,
                      "geometry": dict, "xfoil": list}
    for key, expected_type in required_types.items():
        if key not in data:
            return fail(f"Отсутствует ключ {key}")
        if not isinstance(data[key], expected_type):
            return fail(f"Ключ {key}: ожидается {expected_type.__name__}, "
                        f"получен {type(data[key]).__name__}")

    # name используется как идентификатор связи между всеми тремя таблицами.
    if not name.strip() or data["name"] != name:
        return fail(f"Имя внутри JSON ({data['name']!r}) не совпадает с именем файла")

    required_nested_keys = {
        "coordinates": {"x", "y"},
        "cst": {"upper_weights", "lower_weights", "leading_edge_weight", "TE_thickness"},
        "geometry": set(GEOMETRY_COLUMNS),
    }
    for key, nested_keys in required_nested_keys.items():
        missing = nested_keys - data[key].keys()
        if missing:
            return fail(f"В разделе {key} отсутствуют ключи: {sorted(missing)}")

    # Координаты пока не переносим в таблицы, но проверяем структуру массивов.
    x, y = data["coordinates"]["x"], data["coordinates"]["y"]
    if not isinstance(x, list) or not isinstance(y, list) or not x or len(x) != len(y):
        return fail("Координаты x и y должны быть непустыми списками одинаковой длины")

    # Геометрические признаки обязаны быть числами, пригодными для статистики.
    for key in GEOMETRY_COLUMNS:
        if not _finite_number(data["geometry"][key]):
            return fail(f"geometry.{key}: ожидается конечное число")

    # Проверяем число коэффициентов на каждой поверхности до разворачивания CST.
    cst = data["cst"]
    for key in ("upper_weights", "lower_weights"):
        weights = cst[key]
        if not isinstance(weights, list) or len(weights) != 8:
            return fail(f"cst.{key}: ожидается список из 8 коэффициентов")
        if not all(_finite_number(value) for value in weights):
            return fail(f"cst.{key}: обнаружен нечисловой или неконечный коэффициент")
    for key in ("leading_edge_weight", "TE_thickness"):
        if not _finite_number(cst[key]):
            return fail(f"cst.{key}: ожидается конечное число")

    # Профиль без успешных режимов не включаем в текущий обучающий датасет.
    if not data["xfoil"]:
        return fail("Отсутствуют результаты XFOIL")
    required_xfoil_keys = {"Re", "alpha", "aerodynamics", "boundary_layer"}
    for i, mode in enumerate(data["xfoil"]):
        if not isinstance(mode, dict):
            return fail(f"Режим XFOIL №{i}: ожидается словарь")
        missing = required_xfoil_keys - mode.keys()
        if missing:
            return fail(f"Режим XFOIL №{i}: отсутствуют ключи {sorted(missing)}")
        if not _finite_number(mode["Re"]) or not _finite_number(mode["alpha"]):
            return fail(f"Режим XFOIL №{i}: Re и alpha должны быть конечными числами")
        coefficients = mode["aerodynamics"]
        if not isinstance(coefficients, list) or len(coefficients) != 5:
            return fail(f"Режим XFOIL №{i}: ожидаются 5 аэродинамических коэффициентов")
        if not all(_finite_number(value) for value in coefficients):
            return fail(f"Режим XFOIL №{i}: нечисловой или неконечный коэффициент")

    # Физические выбросы не удаляем: они будут исследованы в модуле статистики.
    return True, []


# ==================== ПОДГОТОВКА ДАННЫХ ====================


def data_preparation(name, data, geometry_rows, aerodynamics_rows, cst_rows):
    """Добавляет данные одного проверенного профиля в три списка.

    Списки изменяются на месте (append/extend). DataFrame создаются позже,
    один раз на весь набор. Входной JSON не изменяется.
    """
    # 1. Одна строка геометрии. Берём только признаки согласованной схемы.
    geometry = {"name": name}
    for column in GEOMETRY_COLUMNS:
        geometry[column] = data["geometry"][column]
    geometry_rows.append(geometry)

    # 2. Одна строка CST: разворачиваем два списка в отдельные столбцы.
    cst = data["cst"]
    cst_row = {"name": name}
    for i, weight in enumerate(cst["upper_weights"]):
        cst_row[f"upper_weight_{i}"] = weight
    for i, weight in enumerate(cst["lower_weights"]):
        cst_row[f"lower_weight_{i}"] = weight
    cst_row["leading_edge_weight"] = cst["leading_edge_weight"]
    cst_row["TE_thickness"] = cst["TE_thickness"]
    cst_rows.append(cst_row)

    # 3. Одна строка на каждый расчётный режим. Порядок: CL, CD, CDp, CM, L/D.
    # Вместо словарей используем кортежи: схема столбцов уже известна.
    for mode in data["xfoil"]:
        aerodynamics_rows.append((name, mode["Re"], mode["alpha"],
                                  *mode["aerodynamics"]))


def prepare_tables(source, errors_path=ERRORS_PATH):
    """Читает архив, валидирует профили и возвращает три таблицы и счётчики."""
    geometry_rows, aerodynamics_rows, cst_rows = [], [], []
    read_errors, validation_errors = [], []
    profiles_count = modes_count = rejected_count = 0

    for name, data in reader(source, read_errors):
        valid, errors = validator(name, data)
        if not valid:
            validation_errors.extend(errors)
            rejected_count += 1
            continue
        data_preparation(name, data, geometry_rows, aerodynamics_rows, cst_rows)
        # Независимые счётчики исходных записей, а не размерности готовых таблиц.
        profiles_count += 1
        modes_count += len(data["xfoil"])

    # Ошибки чтения также относятся к отклонённым профилям.
    rejected_count += len(read_errors)
    write_errors(read_errors + validation_errors, errors_path)

    # Явная схема сохраняет названия столбцов даже при отсутствии строк.
    geometry_df = pd.DataFrame(geometry_rows, columns=TABLE_COLUMNS["geometry"])
    cst_df = pd.DataFrame(cst_rows, columns=TABLE_COLUMNS["cst"])
    aerodynamics_df = pd.DataFrame(aerodynamics_rows, columns=TABLE_COLUMNS["aerodynamics"])
    # Освобождаем ссылки на накопители после создания таблиц.
    del geometry_rows, aerodynamics_rows, cst_rows
    # Один и тот же идентификатор повторяется для тысяч режимов профиля.
    # category хранит список уникальных имён и компактные целочисленные коды.
    aerodynamics_df["name"] = aerodynamics_df["name"].astype("category")

    counts = {"profiles_count": profiles_count, "modes_count": modes_count,
              "rejected_count": rejected_count,
              "total_profiles": profiles_count + rejected_count}
    return geometry_df, aerodynamics_df, cst_df, counts


# ==================== ПРОВЕРКА ГОТОВЫХ ТАБЛИЦ ====================


def check_df(df, name, expected_rows, expected_columns):
    """Проверяет размер, схему, типы и конечность значений одной таблицы."""
    errors = []
    expected_shape = (expected_rows, len(expected_columns))
    if df.shape != expected_shape:
        errors.append(f"ОШИБКА: {name} - ожидается {expected_shape}, получено {df.shape}")
    if df.empty:
        errors.append(f"ОШИБКА: {name} - таблица пустая")
    if not df.columns.is_unique or set(df.columns) != set(expected_columns):
        errors.append(f"ОШИБКА: {name} - неверные или повторяющиеся названия столбцов")
        # При неправильной схеме обращение к столбцам может завершиться ошибкой.
        return False, errors

    names = df["name"]
    # Проверяем уникальные значения, чтобы не обходить миллионы одинаковых имён.
    if names.isna().any() or any(not isinstance(n, str) or not n.strip()
                                 for n in names.dropna().unique()):
        errors.append(f"ОШИБКА: {name} - некорректные идентификаторы профилей")
    for column in expected_columns:
        if column == "name":
            continue
        values = df[column]
        # Булевы значения не считаются физическими числовыми признаками.
        if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            errors.append(f"ОШИБКА: {name}.{column} - ожидается числовой тип")
            continue
        # Проверяем по столбцам, не создавая полную копию числовой таблицы.
        if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all():
            errors.append(f"ОШИБКА: {name}.{column} - обнаружены NaN или Inf")
    return not errors, errors


def check_tables(geometry_df, aerodynamics_df, cst_df, counts):
    """Проверяет три таблицы и согласованность идентификаторов между ними."""
    errors = []
    for name, df, expected_rows in (
        ("geometry", geometry_df, counts["profiles_count"]),
        ("aerodynamics", aerodynamics_df, counts["modes_count"]),
        ("cst", cst_df, counts["profiles_count"]),
    ):
        _, table_errors = check_df(df, name, expected_rows, TABLE_COLUMNS[name])
        errors.extend(table_errors)
    if errors:
        return False, errors

    # Один профиль = одна строка геометрии и одна строка CST.
    for name, df in (("geometry", geometry_df), ("cst", cst_df)):
        if df["name"].duplicated().any():
            errors.append(f"ОШИБКА: {name} - повторяющиеся идентификаторы профилей")
    if not (set(geometry_df["name"].unique()) == set(cst_df["name"].unique())
            == set(aerodynamics_df["name"].unique())):
        errors.append("ОШИБКА: наборы имён профилей в трёх таблицах различаются")
    # Повторные режимы (name, Re, alpha) не удаляются: их посчитает статистика.
    return not errors, errors


# ==================== СОХРАНЕНИЕ И ЗАГРУЗКА ТАБЛИЦ ====================


def _source_signature(source):
    """Быстрая проверка изменения архива: путь, размер и время модификации."""
    source = Path(source).resolve()
    info = source.stat()
    return {"path": str(source), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def save_tables(geometry_df, aerodynamics_df, cst_df, counts, source_signature,
                folder=TABLES_DIR):
    """Сохраняет три таблицы Parquet и метаданные их формирования."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "metadata.json"
    tables = {"geometry": geometry_df, "aerodynamics": aerodynamics_df, "cst": cst_df}
    temporary = [folder / f"{name}.tmp.parquet" for name in tables]
    metadata_tmp = folder / "metadata.tmp.json"
    try:
        # Сначала пишем временные файлы, затем заменяем старые.
        for (name, df), temp in zip(tables.items(), temporary):
            df.to_parquet(temp, engine="pyarrow", compression="snappy", index=False)
        metadata = {"version": CACHE_VERSION, "source": source_signature, "counts": counts}
        metadata_tmp.write_text(json.dumps(metadata, indent=4, ensure_ascii=False), encoding="utf-8")
        # Если замена прервётся, старые метаданные не должны подтверждать новый набор.
        manifest.unlink(missing_ok=True)
        for name, temp in zip(tables, temporary):
            temp.replace(folder / f"{name}.parquet")
        metadata_tmp.replace(manifest)  # Метаданные публикуются последними.
    finally:
        for temp in [*temporary, metadata_tmp]:
            temp.unlink(missing_ok=True)
    return folder


def load_tables(source, folder=TABLES_DIR):
    """Читает сохранённые таблицы, если они относятся к текущему архиву."""
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if metadata["version"] != CACHE_VERSION or metadata["source"] != _source_signature(source):
        raise ValueError("Архив или версия схемы изменились. Запусти без --from-tables.")
    counts = metadata["counts"]
    required = ("profiles_count", "modes_count", "rejected_count", "total_profiles")
    if (any(type(counts.get(k)) is not int or counts[k] < 0 for k in required)
            or counts["total_profiles"] != counts["profiles_count"] + counts["rejected_count"]):
        raise ValueError("Некорректные счётчики в metadata.json")
    # read_parquet восстанавливает таблицу с сохранёнными типами данных.
    geometry_df = pd.read_parquet(folder / "geometry.parquet", engine="pyarrow")
    aerodynamics_df = pd.read_parquet(folder / "aerodynamics.parquet", engine="pyarrow")
    cst_df = pd.read_parquet(folder / "cst.parquet", engine="pyarrow")
    return geometry_df, aerodynamics_df, cst_df, counts


# ==================== УПРАВЛЕНИЕ ПАЙПЛАЙНОМ ====================


def main(argv=None):
    """Управляет этапами обработки. Возвращает код завершения программы."""
    parser = argparse.ArgumentParser(description="Анализ датасета XFOIL")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--from-tables", action="store_true", help="Читать готовые Parquet вместо ZIP")
    cache.add_argument("--no-cache", action="store_true", help="Не сохранять таблицы Parquet")
    parser.add_argument("--no-plots", action="store_true", help="Только числовая статистика, без графиков")
    parser.add_argument("--sections", nargs="+", choices=["distributions", "coverage", "outliers",
                        "correlations", "pca", "diversity", "inverse_ambiguity"],
                        help="Построить только выбранные группы графиков")
    args = parser.parse_args(argv)

    if not zip_path.is_file():
        print(f"ОШИБКА: Файл не найден: {zip_path}")
        return 1

    # Новый разбор ZIP начинает новый журнал. При загрузке таблиц сохраняем
    # исходный список отклонённых профилей, чтобы не потерять историю проверки.
    if not args.from_tables:
        ERRORS_PATH.write_text("", encoding="utf-8")

    try:
        # Проверяем наличие движка до длительного чтения архива.
        if not args.no_cache:
            try:
                import pyarrow  # noqa: F401 — проверка установленной зависимости
            except ImportError as exc:
                raise ImportError("Для Parquet установи pyarrow: python -m pip install pyarrow. "
                                  "Для работы без сохранения используй --no-cache.") from exc

        signature = _source_signature(zip_path)
        if args.from_tables:
            geometry_df, aerodynamics_df, cst_df, counts = load_tables(zip_path, TABLES_DIR)
        else:
            geometry_df, aerodynamics_df, cst_df, counts = prepare_tables(zip_path, ERRORS_PATH)

        # Не используем результаты, если исходный архив изменился в процессе чтения.
        if signature != _source_signature(zip_path):
            raise ValueError("Исходный архив изменился во время подготовки данных")

        valid, errors = check_tables(geometry_df, aerodynamics_df, cst_df, counts)
        if not valid:
            write_errors(errors, ERRORS_PATH)
            print(f"ОШИБКА: Проверка таблиц не пройдена. Подробности: {ERRORS_PATH}")
            return 1

        print("Все таблицы успешно прошли проверку")
        print(f"JSON-файлов: {counts['total_profiles']}; принятых: {counts['profiles_count']}; "
              f"отклонённых: {counts['rejected_count']}; режимов: {counts['modes_count']}")
        for name, df in (("geometry_df", geometry_df), ("aerodynamics_df", aerodynamics_df),
                         ("cst_df", cst_df)):
            print(f"{name}: {df.shape}")

        # Сохраняем таблицы до длительного построения графиков.
        if not args.from_tables and not args.no_cache:
            save_tables(geometry_df, aerodynamics_df, cst_df, counts, signature, TABLES_DIR)
            print(f"Таблицы сохранены: {TABLES_DIR}")

        # Единственный вызов общей статистики; счётчики ошибок тоже сохраняем.
        statistics = dataset_statistics(geometry_df, aerodynamics_df, cst_df)
        statistics.update({"total_profiles": counts["total_profiles"],
                           "rejected_count": counts["rejected_count"]})
        for key, value in statistics.items():
            print(f"{key}: {value}")
        save_statistics(statistics, output_dir=PLOTS_DIR)
        if not args.no_plots:
            visualization(geometry_df, aerodynamics_df, cst_df,
                          output_dir=PLOTS_DIR, sections=args.sections)
        print(f"Результаты анализа: {PLOTS_DIR}")
    except (OSError, ValueError, KeyError, TypeError, ImportError, zipfile.BadZipFile) as exc:
        # Ошибки уровня всего пайплайна не маскируем под успешное завершение.
        message = f"ОШИБКА: {type(exc).__name__}: {exc}"
        write_errors([message], ERRORS_PATH)
        print(message)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
