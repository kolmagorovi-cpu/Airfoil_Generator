"""Количественные метрики датасета Airfoil_Generator.

Запуск из корня проекта: python src/core/dataset_metrics.py
Вход: tables/{geometry,aerodynamics,cst}.parquet.
Выход: metrics/ (JSON, CSV, PNG). Исходные данные не изменяются.

Методы: Centered Discrepancy, L2-star Discrepancy, Fill Distance,
Shannon Entropy, Mean Pairwise Distance, Conditional Minimum CD.
Комментарии и строки документации «Интерпретация» объясняют смысл и ограничения результатов.

Методические источники (дата обращения 10.12.2026):
- SciPy: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.discrepancy.html
- SciPy: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html
- SciPy: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query.html
- Wendland H. Scattered Data Approximation. Cambridge University Press, 2005.
"""
from pathlib import Path
import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import qmc, entropy
from scipy.spatial import cKDTree, distance
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")  # Графики сохраняются без открытия окон.
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==================== НАСТРОЙКИ ====================
# Путь соответствует dataset_analysis.py при размещении в src/core/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "ML" / "datasets" / "xfoil dataset"
TABLES_DIR = DATASET_DIR / "tables"
OUTPUT_DIR = DATASET_DIR / "metrics"
RANDOM_STATE = 42
DPI = 180

FLOW_COLUMNS = ["Re", "alpha"]
GEOMETRY_COLUMNS = ["max_thickness", "max_thickness_x", "max_camber",
                    "max_camber_x", "max_camber_signed", "area",
                    "trailing_edge_thickness"]
CST_COLUMNS = ([f"upper_weight_{i}" for i in range(8)]
               + [f"lower_weight_{i}" for i in range(8)]
               + ["leading_edge_weight", "TE_thickness"])
INPUT_COLUMNS = ["Re", "alpha", "CL", "CM", "max_thickness", "max_thickness_x"]

# Демонстрационные АБСОЛЮТНЫЕ допуски, НЕ утверждённые требования проекта.
# Порядок соответствует INPUT_COLUMNS. Толщина и её положение — доли хорды.
DEFAULT_TOLERANCES = (50_000.0, 0.25, 0.05, 0.02, 0.005, 0.02)


# ==================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ====================

def _save_json(data, path):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def _save_figure(fig, path):
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)


def _summary(values):
    """Единый формат численной сводки; пустая выборка даёт None, не NaN."""
    a = np.asarray(values, dtype=float)
    if not len(a):
        return None
    q = np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {"count": int(len(a)), "min": float(a.min()), "max": float(a.max()),
            "mean": float(a.mean()), "std_population": float(a.std()),
            **{k: float(v) for k, v in zip(["p05", "q25", "median", "q75", "p95", "p99"], q)}}


def _validate_tables(geometry, aero, cst):
    """Проверяем только необходимые поля. Дубликаты геометрий не удаляем."""
    for label, df, columns in [("geometry", geometry, GEOMETRY_COLUMNS),
                               ("aerodynamics", aero, ["Re", "alpha", "CL", "CM", "CD"]),
                               ("cst", cst, CST_COLUMNS)]:
        if df.empty or not df.columns.is_unique or not set(["name", *columns]).issubset(df.columns):
            raise ValueError(f"{label}: пустая таблица, неправильная схема или повтор столбцов")
        if df["name"].isna().any():
            raise ValueError(f"{label}: пропуски в name")
        for col in columns:
            if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                raise ValueError(f"{label}.{col}: требуется числовой тип")
            if not np.isfinite(df[col].to_numpy(dtype=float)).all():
                raise ValueError(f"{label}.{col}: NaN или Inf")
    if geometry["name"].duplicated().any() or cst["name"].duplicated().any():
        raise ValueError("Повторяющийся идентификатор name в geometry или CST")
    if not set(geometry["name"]) == set(aero["name"]) == set(cst["name"]):
        raise ValueError("Множества идентификаторов профилей различаются")
    if (aero["Re"] <= 0).any() or (aero["CD"] < 0).any():
        raise ValueError("Обнаружены Re <= 0 или CD < 0; проверьте исходные расчёты")


def load_tables(folder=TABLES_DIR):
    """Читает уже подготовленные таблицы. Для Parquet необходим pyarrow."""
    folder = Path(folder)
    tables = [pd.read_parquet(folder / f"{name}.parquet", engine="pyarrow")
              for name in ("geometry", "aerodynamics", "cst")]
    return tuple(tables)


def _matrix(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Требуется непустая конечная двумерная числовая матрица")
    return x


def normalize_unit_cube(values, columns, bounds=None):
    """Min-max: x -> (x-L)/(U-L). qmc.discrepancy требует диапазон [0,1].

    Интерпретация: метрики покрытия зависят от выбранной области. По умолчанию
    это наблюдаемый прямоугольник, а не утверждённая область требований.
    Постоянные измерения исключаются, их список сохраняется в отчёте.
    При явно заданных границах точки вне области вызывают ошибку, а не обрезаются.
    """
    x = _matrix(values)
    if len(columns) != x.shape[1]:
        raise ValueError("Количество имён столбцов не соответствует матрице")
    lo, hi = (x.min(axis=0), x.max(axis=0)) if bounds is None else (
        np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float))
    if lo.shape != (x.shape[1],) or hi.shape != lo.shape or not np.isfinite([lo, hi]).all() or np.any(hi < lo):
        raise ValueError("Некорректные границы нормализации")
    if np.any(x < lo) or np.any(x > hi):
        raise ValueError("Данные выходят за заданные границы области")
    active = hi > lo
    z = (x[:, active] - lo[active]) / (hi[active] - lo[active])
    info = {"bounds_source": "observed_min_max" if bounds is None else "explicit",
            "columns": list(columns), "active_columns": [c for c, a in zip(columns, active) if a],
            "constant_columns_removed": [c for c, a in zip(columns, active) if not a],
            "lower_bounds": lo.tolist(), "upper_bounds": hi.tolist(),
            "dimension": int(active.sum())}
    return z, info


# ==================== 1–2. DISCREPANCY ====================

def discrepancy_metrics(unit_values, sample_size=4096, repeats=3, seed=RANDOM_STATE):
    """Centered Discrepancy (CD) и L2-star Discrepancy.

    qmc.discrepancy получает N x d точек в единичном кубе, возвращает число.
    Это отклонение эмпирического распределения от равномерного в кубе.
    Интерпретация: меньше — более равномерно, в рамках одной и той же области,
    размерности и размера выборки. Нет универсальной нормы. CD и L2-star
    имеют разные определения; сравнивать их численно между собой нельзя.
    SciPy возвращает CD без извлечения квадратного корня; L2-star — с корнем.

    Сложность точного расчёта квадратична по N. Для миллионов режимов берём
    несколько случайных подвыборок без возвращения (сохраняем частотный вес).
    Для малых наборов — все точки. Равномерная MC-выборка того же размера
    служит ориентиром, а не порогом годности и не статистическим тестом.
    """
    x = _matrix(unit_values)
    if np.any(x < 0) or np.any(x > 1) or sample_size < 1 or repeats < 1:
        raise ValueError("Некорректные параметры discrepancy")
    rng = np.random.default_rng(seed)
    n = min(len(x), sample_size)
    exact = n == len(x)
    rows = []
    for i in range(repeats):
        sample = x if exact else x[rng.choice(len(x), size=n, replace=False)]
        reference = rng.random((n, x.shape[1]))
        # При полном наборе вычисляем значение данных только один раз.
        observed = {m: qmc.discrepancy(sample, method=m) for m in ("CD", "L2-star")} if i == 0 or not exact else rows[0]["observed"]
        rows.append({"repeat": i + 1, "observed": observed,
                     "uniform_random_reference": {m: qmc.discrepancy(reference, method=m) for m in ("CD", "L2-star")}})
    result = {"n_total": int(len(x)), "n_used_per_repeat": int(n), "exact_full_data": exact,
              "repeats": repeats, "seed": seed, "runs": rows}
    for m in ("CD", "L2-star"):
        result[m] = {"observed": _summary([r["observed"][m] for r in rows]),
                     "uniform_random_reference": _summary([r["uniform_random_reference"][m] for r in rows])}
    return result


# ==================== 3. FILL DISTANCE ====================

def fill_distance(unit_values, probe_power=12, seed=RANDOM_STATE, grid_size=201):
    """h(X,Omega) = sup_{q in Omega} min_{x in X} ||q-x||_2.

    Используем все исходные точки (не подвыборку) в дереве cKDTree.
    В 1D/2D проверяем регулярную сетку, включая границы; в остальных случаях
    2**probe_power точек Соболя + все углы куба (для d<=10).
    query(..., k=1) возвращает расстояние и индекс ближайшей точки.

    Интерпретация: меньше — меньше максимальный обнаруженный пробел.
    Полученное значение является НИЖНЕЙ оценкой истинного fill distance;
    в 1D/2D дополнительно даём гарантированную верхнюю оценку по шагу сетки.
    В 6D куб может включать физически недостижимые комбинации требований.
    Большое значение не доказывает необходимость добавлять именно эти режимы.
    """
    x = _matrix(unit_values)
    if np.any(x < 0) or np.any(x > 1) or not 1 <= probe_power <= 20 or grid_size < 2:
        raise ValueError("Некорректные параметры fill distance")
    d = x.shape[1]
    if d <= 2:
        axes = [np.linspace(0, 1, grid_size)] * d
        probes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
        probe_type = "regular_grid_including_boundary"
        error_bound = np.sqrt(d) / (2 * (grid_size - 1))
    else:
        probes = qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(probe_power)
        if d <= 10:
            probes = np.vstack([probes, np.array(list(product([0.0, 1.0], repeat=d)))])
        probe_type = "scrambled_sobol_plus_corners_if_d_le_10"
        error_bound = None
    # Повторные координаты не влияют на расстояние до множества.
    sites = np.unique(x, axis=0) if d <= 2 else x
    tree = cKDTree(sites)
    distances, _ = tree.query(probes, k=1, workers=-1)
    i = int(np.argmax(distances))
    h = float(distances[i])
    report = {"n_data": len(x), "n_tree_points": len(sites), "n_probes": len(probes), "probe_type": probe_type,
              "fill_distance_lower_bound": h,
              "fill_distance_upper_bound_grid": None if error_bound is None else min(float(np.sqrt(d)), h + float(error_bound)),
              "worst_probe_normalized": probes[i].tolist(),
              "probe_distance_statistics": _summary(distances)}
    return report, probes, distances


# ==================== 4. SHANNON ENTROPY ====================

def shannon_entropy(unit_values, bins=20):
    """H = -sum(p_i log2(p_i)); p_i — частота попадания точки в ячейку.

    Интерпретация: H/log2(B) близко к 1 — частоты по B ячейкам близки к
    равномерным; близко к 0 — данные сконцентрированы. Пустые ячейки включены
    в B, но дают нулевой вклад в H. Occupancy — доля непустых ячеек.
    Сравнивать только при одинаковых границах, bins, размерности и весах.
    Для малого N максимальное достижимое H ограничено log2(N), поэтому
    дополнительно сообщаем H / log2(min(B,N)). Это не доказательство покрытия.
    В многомерном пространстве сетку храним разреженно, не B отдельных ячеек.
    """
    x = _matrix(unit_values)
    d = x.shape[1]
    if np.any(x < 0) or np.any(x > 1) or bins < 2 or bins ** d > np.iinfo(np.int64).max:
        raise ValueError("Некорректная сетка энтропии")
    indices = np.minimum((x * bins).astype(np.int64), bins - 1)
    codes = np.ravel_multi_index(indices.T, (bins,) * d)
    unique, counts = np.unique(codes, return_counts=True)
    total_cells = bins ** d
    h = float(entropy(counts, base=2))  # SciPy сам нормирует частоты.
    hmax = float(np.log2(total_cells))
    cap = float(np.log2(min(total_cells, len(x))))
    report = {"bins_per_dimension": bins, "dimension": d, "n_data": len(x),
              "total_cells": total_cells, "occupied_cells": len(unique),
              "occupancy_ratio": len(unique) / total_cells,
              "entropy_bits": h, "maximum_entropy_bits": hmax,
              "normalized_entropy": h / hmax,
              "normalized_entropy_sample_bound": h / cap if cap > 0 else None,
              "marginal_entropy": []}
    for j in range(d):
        c = np.bincount(indices[:, j], minlength=bins)
        report["marginal_entropy"].append({"axis": j, "entropy_bits": float(entropy(c, base=2)),
                                           "normalized_entropy": float(entropy(c, base=2) / np.log2(bins)),
                                           "occupied_bins": int(np.count_nonzero(c))})
    return report, unique, counts


# ==================== 5. MEAN PAIRWISE DISTANCE ====================

def mean_pairwise_distance(values, columns):
    """MPD = 2/(N(N-1)) sum_{i<j} ||z_i-z_j||_2.

    StandardScaler приводит каждый непостоянный признак к нулевому среднему
    и единичной дисперсии. pdist возвращает N(N-1)/2 расстояний без диагонали.
    Интерпретация: большее MPD означает больший средний разброс параметров
    при фиксированном масштабировании, но не гарантирует равномерность.
    Важно: после отдельной стандартизации разных выборок сравнение MPD может
    вводить в заблуждение; для Train/Test следует использовать один scaler.
    MPD в CST — разнообразие параметризаций, а не физических контуров.
    Точные совпадения сохраняются и участвуют в расчёте как нулевые расстояния.
    """
    x = _matrix(values)
    if len(columns) != x.shape[1]:
        raise ValueError("Несовпадение числа признаков MPD")
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    distances = distance.pdist(z, metric="euclidean")
    return {"n_profiles": len(x), "n_pairs": len(distances),
            "columns": list(columns), "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "mean_pairwise_distance": float(distances.mean()) if len(distances) else None,
            "zero_distance_pairs": int(np.count_nonzero(distances == 0)),
            "distance_statistics": _summary(distances)}, distances


# ==================== 6. CONDITIONAL MINIMUM CD ====================

def conditional_minimum_cd(requirements, cd, names, tolerances=DEFAULT_TOLERANCES,
                           query_count=2000, seed=RANDOM_STATE, targets=None):
    """Ищет минимальный НАБЛЮДАЕМЫЙ CD при каждом заданном векторе условий.

    Вектор u = (Re, alpha, CL, CM, max_thickness, max_thickness_x).
    Кандидат допустим, только если |u_j - target_j| <= tolerance_j для ВСЕХ j.
    Делим координаты на абсолютные допуски и ищем соседей в L_inf-шаре
    радиуса 1 через cKDTree.query_ball_point(p=inf). Это прямоугольная область
    в физических единицах, а не сфера в стандартизированном пространстве.
    Все режимы участвуют в поиске; случайно выбираются только запросы.
    При targets=None запросы — реальные строки (включая саму строку).
    Дополнительно ищем минимум среди ДРУГИХ имён профилей, если известно имя.

    Интерпретация: minimum_cd — нижняя наблюдаемая граница CD при допусках.
    Меньше — лучше по критерию сопротивления; это не доказанный физический
    минимум. Малое число допустимых профилей означает слабую опору данных.
    Положительное improvement_cd показывает возможное улучшение исходного CD
    в рамках заданных допусков. Нулевое улучшение не доказывает оптимальность.
    Отсутствие кандидатов означает отсутствие примера в датасете, а не
    физическую невозможность. Большие допуски могут давать заниженный ориентир.
    """
    x = _matrix(requirements)
    cd = np.asarray(cd, dtype=float)
    names = np.asarray(names, dtype=object)  # Без многомиллионного массива Unicode фиксированной ширины.
    tol = np.asarray(tolerances, dtype=float)
    if x.shape[1] != len(INPUT_COLUMNS) or tol.shape != (x.shape[1],) or not np.isfinite(tol).all() or np.any(tol <= 0):
        raise ValueError("Необходимы шесть положительных конечных допусков")
    if cd.shape != (len(x),) or names.shape != (len(x),) or not np.isfinite(cd).all() or np.any(cd < 0):
        raise ValueError("Некорректные CD или идентификаторы")
    if query_count < 1:
        raise ValueError("query_count должен быть положительным")
    rng = np.random.default_rng(seed)
    if targets is None:
        idx = rng.choice(len(x), size=min(len(x), query_count), replace=False)
        target_x, target_names, target_cd = x[idx], names[idx], cd[idx]
        target_ids = idx
    else:
        target_x = _matrix(targets[INPUT_COLUMNS].to_numpy(dtype=float))
        target_names = targets["name"].fillna("").astype(str).to_numpy() if "name" in targets else np.full(len(target_x), "")
        target_cd = targets["CD"].to_numpy(dtype=float) if "CD" in targets else np.full(len(target_x), np.nan)
        if np.isinf(target_cd).any() or np.any(target_cd < 0):
            raise ValueError("Некорректный CD в файле запросов")
        target_ids = np.full(len(target_x), -1)
    # Смещение уменьшает величину координат и ошибки округления.
    origin = x.min(axis=0)
    scaled = (x - origin) / tol
    scaled_targets = (target_x - origin) / tol
    tree = cKDTree(scaled)
    # Кодируем имена один раз: быстрее подсчитывать уникальные профили.
    name_codes, _ = pd.factorize(names, sort=False)
    rows = []
    # Числовой запас на округление при поиске; точная проверка ниже в исходных единицах.
    search_radius = 1.0 + 1e-12 + 8 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(scaled))), float(np.max(np.abs(scaled_targets))))
    for i in tqdm(range(len(target_x)), desc="Условный минимум CD", unit="запрос"):
        candidates = np.asarray(tree.query_ball_point(scaled_targets[i], r=search_radius, p=np.inf), dtype=np.intp)
        if len(candidates):
            # Исключаем все точки, не прошедшие физические допуски.
            candidates = candidates[np.all(np.abs(x[candidates] - target_x[i]) <= tol, axis=1)]
        row = {"query_id": i, "source_row": int(target_ids[i]), "target_name": target_names[i],
               "target_CD": target_cd[i], **{f"target_{k}": v for k, v in zip(INPUT_COLUMNS, target_x[i])},
               "candidate_modes": len(candidates), "candidate_profiles": len(np.unique(name_codes[candidates]))}
        # Даже при отсутствии кандидатов сохраняем одинаковую схему CSV.
        row.update({"minimum_cd": np.nan, "best_name": "", "best_row": -1,
                    "improvement_cd": np.nan, "other_candidate_modes": np.nan,
                    "other_candidate_profiles": np.nan, "other_minimum_cd": np.nan,
                    "other_best_name": "", "other_best_row": -1,
                    **{f"best_{k}": np.nan for k in INPUT_COLUMNS}})
        if len(candidates):
            # При равных CD выбираем меньший индекс строки — воспроизводимость.
            best = int(candidates[np.lexsort((candidates, cd[candidates]))[0]])
            row.update({"minimum_cd": cd[best], "best_name": names[best], "best_row": best,
                        "improvement_cd": target_cd[i] - cd[best],
                        **{f"best_{k}": v for k, v in zip(INPUT_COLUMNS, x[best])}})
        if target_names[i] != "":
            other = candidates[names[candidates] != target_names[i]]
            row.update({"other_candidate_modes": len(other), "other_candidate_profiles": len(np.unique(name_codes[other]))})
            if len(other):
                best_other = int(other[np.lexsort((other, cd[other]))[0]])
                row.update({"other_minimum_cd": cd[best_other], "other_best_name": names[best_other], "other_best_row": best_other})
        rows.append(row)
    result = pd.DataFrame(rows)
    known = result["target_name"].ne("")
    found = result["minimum_cd"].notna()
    other_found = result["other_minimum_cd"].notna()
    report = {"target_source": "sampled_existing_modes" if targets is None else "external_csv",
              "tolerances_absolute": dict(zip(INPUT_COLUMNS, tol.tolist())),
              "candidate_pool_modes": len(x), "queries": len(result),
              "found": int(found.sum()), "not_found": int((~found).sum()),
              "found_fraction": float(found.mean()), "queries_with_known_name": int(known.sum()),
              "found_other_profile": int(other_found.sum()),
              "other_profile_found_fraction": float(other_found[known].mean()) if known.any() else None,
              "candidate_profiles": _summary(result["candidate_profiles"]),
              "candidate_modes": _summary(result["candidate_modes"]),
              "minimum_cd": _summary(result["minimum_cd"].dropna()),
              "other_minimum_cd": _summary(result["other_minimum_cd"].dropna()),
              "improvement_cd": _summary(result["improvement_cd"].dropna())}
    return report, result


# ==================== СОХРАНЕНИЕ И ВИЗУАЛИЗАЦИЯ ====================

def _coverage_report(values, columns, folder, sample_size, repeats, probe_power,
                     bins, bounds, seed, plots):
    folder.mkdir(parents=True, exist_ok=True)
    z, normalization = normalize_unit_cube(values, columns, bounds)
    report = {"normalization": normalization, "n_points": len(z)}
    if z.shape[1] == 0:
        report["status"] = "all_columns_constant_metrics_undefined"
        _save_json(report, folder / "summary.json")
        return report
    disc = discrepancy_metrics(z, sample_size, repeats, seed)
    fill, probes, distances = fill_distance(z, probe_power, seed)
    ent, codes, counts = shannon_entropy(z, bins)
    for item, name in zip(ent["marginal_entropy"], normalization["active_columns"]):
        item["column"] = name
    # Сохраняем координаты обнаруженного пробела также в физических единицах.
    lo, hi = np.array(normalization["lower_bounds"]), np.array(normalization["upper_bounds"])
    active = hi > lo
    worst = lo.copy()
    worst[active] += (hi[active] - lo[active]) * np.array(fill["worst_probe_normalized"])
    fill["worst_probe_original_units"] = dict(zip(columns, worst.tolist()))
    report.update({"discrepancy": disc, "fill_distance": fill, "shannon_entropy": ent})
    _save_json(report, folder / "summary.json")
    pd.DataFrame(ent["marginal_entropy"]).to_csv(folder / "marginal_entropy.csv", index=False)
    probe_df = pd.DataFrame(probes, columns=normalization["active_columns"])
    probe_df["nearest_distance"] = distances
    probe_df.to_csv(folder / "fill_probes_normalized.csv", index=False)
    # Разреженная таблица непустых ячеек (индексы нормализованной сетки).
    cells = pd.DataFrame(np.array(np.unravel_index(codes, (bins,) * z.shape[1])).T,
                         columns=normalization["active_columns"])
    cells["count"] = counts
    cells.to_csv(folder / "occupied_cells.csv", index=False)
    if plots:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(distances, bins=50)
        ax.set(xlabel="Nearest distance to dataset (normalized)", ylabel="Probe count", title="Fill distance: distribution of probe distances")
        _save_figure(fig, folder / "fill_distance_hist.png")
        if z.shape[1] == 2:
            fig, ax = plt.subplots(figsize=(8, 6))
            p = ax.scatter(probes[:, 0], probes[:, 1], c=distances, s=4, cmap="viridis")
            fig.colorbar(p, ax=ax, label="Distance to nearest data point")
            ax.set(xlabel=normalization["active_columns"][0] + " (normalized)", ylabel=normalization["active_columns"][1] + " (normalized)", title="Coverage gaps")
            _save_figure(fig, folder / "fill_distance_map.png")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(normalization["active_columns"], [r["normalized_entropy"] for r in ent["marginal_entropy"]])
        ax.set(ylim=(0, 1.05), ylabel="H / log2(bins)", title="Marginal normalized Shannon entropy")
        ax.tick_params(axis="x", labelrotation=25)
        _save_figure(fig, folder / "entropy_marginal.png")
    return report


def run_metrics(geometry_df, aerodynamics_df, cst_df, output_dir=OUTPUT_DIR, *,
                discrepancy_sample=4096, discrepancy_repeats=3, probe_power=12,
                bins_2d=20, bins_nd=5, conditional_queries=2000,
                tolerances=DEFAULT_TOLERANCES, flow_bounds=None, seed=RANDOM_STATE,
                targets=None, plots=True):
    """Единая точка входа; возвращает итоговый словарь и сохраняет отчёты.

    Покрытие считаем для 4 пространств: режимы (все строки), уникальные
    сочетания Re-alpha, два геометрических требования, шесть требований сети.
    Уникальные режимы показывают наличие точек, а все строки — их частотный вес.
    Для геометрии и CST один профиль = одна строка независимо от числа режимов.
    """
    _validate_tables(geometry_df, aerodynamics_df, cst_df)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Не объединяем три большие таблицы через merge: подставляем только два нужных
    # геометрических столбца, сохраняя исходный порядок аэродинамических строк.
    geometry_index = geometry_df.set_index("name")
    requirements = np.empty((len(aerodynamics_df), len(INPUT_COLUMNS)), dtype=float)
    for i, col in enumerate(INPUT_COLUMNS):
        if col in aerodynamics_df.columns and col in ("Re", "alpha", "CL", "CM"):
            requirements[:, i] = aerodynamics_df[col].to_numpy(dtype=float)
        else:
            requirements[:, i] = aerodynamics_df["name"].map(geometry_index[col]).to_numpy(dtype=float)
    flow = requirements[:, :2]
    flow_unique = np.unique(flow, axis=0)
    geometry_inputs = geometry_df[["max_thickness", "max_thickness_x"]].to_numpy(dtype=float)
    bounds = flow_bounds  # tuple(lower, upper), или наблюдаемый диапазон.
    full_bounds = None
    if bounds is not None:
        full_bounds = (np.r_[bounds[0], requirements[:, 2:].min(axis=0)],
                       np.r_[bounds[1], requirements[:, 2:].max(axis=0)])
    summary = {"n_profiles": len(geometry_df), "n_modes": len(aerodynamics_df), "seed": seed,
               "coverage": {}, "diversity": {},
               "method_notes": {"coverage_domain": "axis-aligned box; not necessarily physically feasible",
                                "discrepancy": "CD and L2-star differ in definition; compare within method",
                                "conditional": "observed minimum only; tolerances configurable, not validated design requirements"}}
    spaces = [("flow_all_modes", flow, FLOW_COLUMNS, bins_2d, bounds),
              ("flow_unique_sites", flow_unique, FLOW_COLUMNS, bins_2d, bounds),
              ("geometry_requirements", geometry_inputs, ["max_thickness", "max_thickness_x"], bins_2d, None),
              ("network_requirements", requirements, INPUT_COLUMNS, bins_nd, full_bounds)]
    for name, values, columns, bins, domain in tqdm(spaces, desc="Метрики покрытия", unit="пространство"):
        summary["coverage"][name] = _coverage_report(values, columns, output / "coverage" / name,
                                                        discrepancy_sample, discrepancy_repeats, probe_power,
                                                        bins, domain, seed, plots)
    folder = output / "diversity"
    folder.mkdir(exist_ok=True)
    for name, df, columns in [("cst", cst_df, CST_COLUMNS), ("geometry", geometry_df, GEOMETRY_COLUMNS)]:
        report, distances = mean_pairwise_distance(df[columns].to_numpy(dtype=float), columns)
        summary["diversity"][name] = report
        _save_json(report, folder / f"mpd_{name}.json")
        if plots and len(distances):
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(distances, bins=50)
            ax.axvline(report["mean_pairwise_distance"], color="black", linestyle="--", label="MPD")
            ax.set(xlabel="Standardized Euclidean distance", ylabel="Pair count", title=f"Pairwise distances: {name}")
            ax.legend()
            _save_figure(fig, folder / f"mpd_{name}.png")
    folder = output / "conditional_cd"
    folder.mkdir(exist_ok=True)
    report, matches = conditional_minimum_cd(requirements, aerodynamics_df["CD"].to_numpy(dtype=float),
                                             aerodynamics_df["name"].to_numpy(), tolerances,
                                             conditional_queries, seed, targets)
    summary["conditional_minimum_cd"] = report
    _save_json(report, folder / "summary.json")
    matches.to_csv(folder / "matches.csv", index=False)
    if plots:
        valid = matches.dropna(subset=["target_CD", "minimum_cd"])
        if len(valid):
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.scatter(valid["target_CD"], valid["minimum_cd"], s=8, alpha=0.4)
            lo = min(valid["target_CD"].min(), valid["minimum_cd"].min())
            hi = max(valid["target_CD"].max(), valid["minimum_cd"].max())
            ax.plot([lo, hi], [lo, hi], "k--", label="No change")
            ax.set(xlabel="Target CD", ylabel="Minimum observed CD", title="Conditional minimum CD")
            ax.legend()
            _save_figure(fig, folder / "minimum_vs_target.png")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(matches["candidate_profiles"], bins=30)
        ax.set(xlabel="Number of admissible profiles", ylabel="Query count", title="Conditional search support")
        _save_figure(fig, folder / "candidate_profiles.png")
    _save_json(summary, output / "metrics_summary.json")
    return summary


# ==================== ЗАПУСК ИЗ ТЕРМИНАЛА ====================

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--discrepancy-sample", type=int, default=4096)
    parser.add_argument("--discrepancy-repeats", type=int, default=3)
    parser.add_argument("--probe-power", type=int, default=12, help="Sobol: 2**power точек в многомерном пространстве")
    parser.add_argument("--bins-2d", type=int, default=20)
    parser.add_argument("--bins-nd", type=int, default=5)
    parser.add_argument("--conditional-queries", type=int, default=2000)
    parser.add_argument("--tolerances", nargs=6, type=float, default=DEFAULT_TOLERANCES,
                        metavar=("RE", "ALPHA", "CL", "CM", "THICKNESS", "X_THICKNESS"),
                        help="Абсолютные допуски в исходных единицах (не утверждённые требования)")
    parser.add_argument("--flow-bounds", nargs=4, type=float, metavar=("RE_MIN", "RE_MAX", "ALPHA_MIN", "ALPHA_MAX"),
                        help="Явные границы области Re-alpha; по умолчанию min/max данных")
    parser.add_argument("--targets", type=Path, help="CSV с шестью INPUT_COLUMNS; name и CD необязательны")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    try:
        tables = load_tables(args.tables_dir)
        bounds = None if args.flow_bounds is None else ([args.flow_bounds[0], args.flow_bounds[2]], [args.flow_bounds[1], args.flow_bounds[3]])
        targets = pd.read_csv(args.targets) if args.targets else None
        print("Допуски условного поиска (исследовательские):", dict(zip(INPUT_COLUMNS, args.tolerances)))
        result = run_metrics(*tables, args.output_dir, discrepancy_sample=args.discrepancy_sample,
                             discrepancy_repeats=args.discrepancy_repeats, probe_power=args.probe_power,
                             bins_2d=args.bins_2d, bins_nd=args.bins_nd, conditional_queries=args.conditional_queries,
                             tolerances=args.tolerances, flow_bounds=bounds, seed=args.seed,
                             targets=targets, plots=not args.no_plots)
        for name, values in result["coverage"].items():
            if "discrepancy" not in values:
                print(f"{name}: метрики не определены (все параметры постоянные)")
                continue
            print(f"{name}: CD discrepancy={values['discrepancy']['CD']['observed']['mean']:.6g}; "
                  f"L2-star={values['discrepancy']['L2-star']['observed']['mean']:.6g}; "
                  f"fill >= {values['fill_distance']['fill_distance_lower_bound']:.6g}; "
                  f"H_norm={values['shannon_entropy']['normalized_entropy']:.6g}")
        for name, values in result["diversity"].items():
            print(f"MPD {name}: {values['mean_pairwise_distance']}")
        print(f"Условный минимум CD: {result['conditional_minimum_cd']['found']}/{result['conditional_minimum_cd']['queries']} запросов с кандидатами")
        print(f"Результаты: {args.output_dir.resolve()}")
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        print(f"ОШИБКА: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
