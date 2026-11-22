"""CST-аппроксимация профилей и проверка среднего отклонения ординат."""

import csv
import shutil
from pathlib import Path

import aerosandbox as asb
import numpy as np

# Файл размещается в src/core/ проекта Airfoil_Generator.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CST_DIR = PROJECT_ROOT / "data" / "cst"

# Средняя абсолютная ошибка не должна превышать 5% от max(|y|).
MEAN_Y_ERROR_FRACTION = 0.05


def check_cst_error(coordinates, kulfan):
    """Вычислить MAE_y и допуск по исходным координатам профиля.

    coordinates: ndarray (N, 2), порядок точек Selig.
    kulfan: объект AeroSandbox KulfanAirfoil.
    Возвращает (mean_abs_y_error, y_max, tolerance).
    """
    # Точка передней кромки разделяет верхнюю и нижнюю поверхности.
    leading_edge_index = int(np.argmin(coordinates[:, 0]))
    if leading_edge_index == 0 or leading_edge_index == len(coordinates) - 1:
        raise ValueError("Не удалось разделить верхнюю и нижнюю поверхности")

    upper_x = coordinates[:leading_edge_index + 1, 0]
    lower_x = coordinates[leading_edge_index + 1:, 0]

    # Находим y восстановленной поверхности на исходных x.
    upper_cst = np.asarray(kulfan.upper_coordinates(x_over_c=upper_x), dtype=float)
    lower_cst = np.asarray(kulfan.lower_coordinates(x_over_c=lower_x), dtype=float)
    reconstructed = np.vstack((upper_cst, lower_cst))

    if reconstructed.shape != coordinates.shape:
        raise ValueError("Размеры исходных и восстановленных координат не совпадают")
    if not np.isfinite(reconstructed).all():
        raise ValueError("Восстановленные координаты содержат NaN или бесконечность")

    # Берём абсолютные отклонения, чтобы ошибки с разными знаками не компенсировались.
    absolute_y_errors = np.abs(coordinates[:, 1] - reconstructed[:, 1])
    mean_abs_y_error = float(np.mean(absolute_y_errors))

    # Максимальная по модулю ордината исходного профиля.
    y_max = float(np.max(np.abs(coordinates[:, 1])))
    tolerance = MEAN_Y_ERROR_FRACTION * y_max

    return mean_abs_y_error, y_max, tolerance


def save_cst(file_path):
    """Аппроксимировать профиль и сохранить параметры только при успешной проверке."""
    file_path = Path(file_path)
    coordinates = np.loadtxt(file_path)

    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 4:
        raise ValueError(f"Неверная форма массива координат: {coordinates.shape}")
    if not np.isfinite(coordinates).all():
        raise ValueError("Координаты содержат NaN или бесконечность")
    if np.any((coordinates[:, 0] < 0) | (coordinates[:, 0] > 1)):
        raise ValueError("Координаты x должны находиться в диапазоне [0, 1]")

    airfoil = asb.Airfoil(name=file_path.stem, coordinates=coordinates)
    kulfan = airfoil.to_kulfan_airfoil(
        n_weights_per_side=8,
        N1=0.5,
        N2=1.0,
        normalize_coordinates=False,  # Уже нормализовано в coordinates.py.
        use_leading_edge_modification=True,
    )

    # 8 коэффициентов верхней поверхности, 8 нижней, LE и толщина TE.
    coefficients = np.concatenate((
        np.asarray(kulfan.upper_weights),
        np.asarray(kulfan.lower_weights),
        [kulfan.leading_edge_weight, kulfan.TE_thickness],
    ))
    if coefficients.size != 18 or not np.isfinite(coefficients).all():
        raise ValueError("Получены некорректные коэффициенты CST")

    mean_abs_y_error, y_max, tolerance = check_cst_error(coordinates, kulfan)

    # Не сохраняем профили с ошибкой выше допуска.
    output_path = None
    if mean_abs_y_error <= tolerance:
        CST_DIR.mkdir(parents=True, exist_ok=True)
        output_path = CST_DIR / file_path.name
        np.savetxt(output_path, coefficients, fmt="%.10f")

    return output_path, mean_abs_y_error, y_max, tolerance


def clear_folder(folder):
    """Удалить всё содержимое папки CST, сохранив саму папку."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    deleted = 0
    for path in folder.iterdir():
        if path.is_symlink() or path.is_file():
            path.unlink()                   # Удаляем файлы и ссылки.
        elif path.is_dir():
            shutil.rmtree(path)             # Удаляем вложенные каталоги с содержимым.
        else:
            continue
        deleted += 1
    return deleted


def main():
    if not PROCESSED_DIR.is_dir():
        raise FileNotFoundError(f"Папка подготовленных профилей не найдена: {PROCESSED_DIR}")

    files = sorted(PROCESSED_DIR.rglob("*.dat"))
    print(f"Найдено подготовленных профилей: {len(files)}")

    deleted = clear_folder(CST_DIR)
    print(f"Очищена папка {CST_DIR}: удалено элементов {deleted}")

    # Отчёт располагается вне папки CST, чтобы в ней были только принятые .dat.
    report_path = PROJECT_ROOT / "data" / "cst_fit_errors.csv"
    success = 0
    passed = 0

    with report_path.open("w", newline="", encoding="utf-8") as report_file:
        writer = csv.writer(report_file)
        writer.writerow(["name", "mean_abs_y_error", "y_max", "tolerance", "status"])

        for file_path in files:
            try:
                output_path, mean_error, y_max, tolerance = save_cst(file_path)
            except (ValueError, OSError, RuntimeError, IndexError) as exc:
                print(f"Ошибка {file_path.name}: {exc}")
                writer.writerow([file_path.name, "", "", "", "ERROR"])
                continue

            status = "OK" if output_path is not None else "OVER_TOLERANCE"
            writer.writerow([file_path.name, mean_error, y_max, tolerance, status])
            print(
                f"{file_path.name}: mean|dy|={mean_error:.6f}, "
                f"допуск={tolerance:.6f} [{status}]"
            )
            success += 1
            if output_path is not None:
                passed += 1

    print(f"Обработано: {success}/{len(files)}; в пределах допуска: {passed}/{success}")
    print(f"Отчёт об ошибках: {report_path}")


if __name__ == "__main__":
    main()
