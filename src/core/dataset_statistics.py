"""Статистика и визуализация датасета аэродинамических профилей.

Модуль принимает готовые DataFrame и не читает ZIP повторно.
Все графики сохраняются в PNG; исходные таблицы не изменяются.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import distance, cKDTree
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import seaborn as sns
from tqdm import tqdm

# Настройки проекта. При импорте модуля папки не создаются.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
output_dir = PROJECT_ROOT / "ML" / "datasets" / "xfoil dataset" / "plots"
DPI = 300
BINS = 50
RANDOM_STATE = 42

# Фиксированный порядок коэффициентов нужен для сопоставления профилей.
CST_COLUMNS = ([f"upper_weight_{i}" for i in range(8)]
               + [f"lower_weight_{i}" for i in range(8)]
               + ["leading_edge_weight", "TE_thickness"])
GEOMETRY_COLUMNS = ["max_thickness", "max_thickness_x", "max_camber",
                    "max_camber_x", "max_camber_signed", "area",
                    "trailing_edge_thickness"]
AERO_COLUMNS = ["Re", "alpha", "CL", "CD", "CDp", "CM", "L/D"]
# CD является целевой величиной для минимизации, а не фиксированным условием.
INPUT_COLUMNS = ["Re", "alpha", "CL", "CM", "max_thickness", "max_thickness_x"]


def _directory(root, *parts):
    """Создаёт директорию только в момент сохранения результатов."""
    folder = Path(root).joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _filename(name):
    # L/D не может использоваться как имя файла без замены символа '/'.
    return str(name).replace("/", "_").replace("\\", "_")


def _save(fig, path):
    """Сохраняет и закрывает конкретную Figure даже при ошибке записи."""
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)


def _datasets(geometry_df, aerodynamics_df, cst_df):
    return {"geometry": geometry_df, "aerodynamics": aerodynamics_df, "cst": cst_df}


def _validate_tables(geometry_df, aerodynamics_df, cst_df):
    """Проверки, необходимые именно для статистики, объединения и PCA."""
    for name, df, columns in [("geometry", geometry_df, GEOMETRY_COLUMNS),
                              ("aerodynamics", aerodynamics_df, AERO_COLUMNS),
                              ("cst", cst_df, CST_COLUMNS)]:
        missing = set(["name", *columns]) - set(df.columns)
        if df.empty or missing or not df.columns.is_unique:
            raise ValueError(f"{name}: пустая таблица, повтор столбцов или нет ключей {missing}")
        if df["name"].isna().any():
            raise ValueError(f"{name}: пропуски в name")
        if any(not pd.api.types.is_numeric_dtype(df[col]) for col in columns):
            raise ValueError(f"{name}: ожидаются числовые признаки")
        if not np.isfinite(df[columns].to_numpy(dtype=float)).all():
            raise ValueError(f"{name}: обнаружены NaN или Inf")
    # Каждый профиль обязан иметь ровно одну строку геометрии и CST.
    if geometry_df["name"].duplicated().any() or cst_df["name"].duplicated().any():
        raise ValueError("Повторяющиеся name в geometry или CST")
    if not (set(geometry_df["name"]) == set(cst_df["name"]) == set(aerodynamics_df["name"])):
        raise ValueError("Наборы имён профилей в трёх таблицах различаются")


def dataset_statistics(geometry_df, aerodynamics_df, cst_df):
    """Возвращает словарь общей статистики (18 показателей)."""
    statistics = {}
    statistics["profiles_count"] = len(geometry_df)
    statistics["modes_count"] = len(aerodynamics_df)
    statistics["cst_count"] = len(cst_df)
    statistics["unique_profiles"] = int(geometry_df["name"].nunique())
    modes_per_profile = aerodynamics_df.groupby("name").size()
    statistics["modes_per_profile_mean"] = float(modes_per_profile.mean())
    statistics["modes_per_profile_min"] = int(modes_per_profile.min())
    statistics["modes_per_profile_max"] = int(modes_per_profile.max())
    statistics["modes_per_profile_median"] = float(modes_per_profile.median())
    # При одном профиле выборочное стандартное отклонение не определено.
    statistics["modes_per_profile_std"] = (float(modes_per_profile.std())
                                             if len(modes_per_profile) > 1 else None)
    statistics["Re_min"] = float(aerodynamics_df["Re"].min())
    statistics["Re_max"] = float(aerodynamics_df["Re"].max())
    statistics["alpha_min"] = float(aerodynamics_df["alpha"].min())
    statistics["alpha_max"] = float(aerodynamics_df["alpha"].max())
    statistics["Re_unique"] = int(aerodynamics_df["Re"].nunique())
    statistics["alpha_unique"] = int(aerodynamics_df["alpha"].nunique())
    statistics["geometry_duplicates"] = int(geometry_df.duplicated().sum())
    statistics["aerodynamics_duplicates"] = int(aerodynamics_df.duplicated(subset=["name", "Re", "alpha"]).sum())
    statistics["cst_duplicates"] = int(cst_df.duplicated().sum())
    return statistics


def save_statistics(statistics, output_dir=output_dir):
    """Сохраняет числовую сводку в JSON. NaN и Inf запрещены форматом."""
    path = _directory(output_dir) / "dataset_statistics.json"
    path.write_text(json.dumps(statistics, indent=4, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path


def _ecdf(ax, values, label=None):
    # Сортируем наблюдения. Доля значений <= x увеличивается на 1/n.
    # Объединение повторов уменьшает число точек на графике.
    x, counts = np.unique(np.asarray(values, dtype=float), return_counts=True)
    if len(x):
        ax.step(np.r_[x[0], x], np.r_[0, np.cumsum(counts) / counts.sum()], where="post", label=label)
    ax.set_ylim(0, 1.02)


def _distribution(values, column, folder):
    """Два отдельных графика по одному числовому признаку."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(x=values, bins=BINS, stat="probability", color="C0", ax=ax)
    ax.set(xlabel=column, ylabel="Probability", title=f"Distribution of {column}")
    ax.grid(alpha=0.25)
    _save(fig, folder / f"{_filename(column)}_hist.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    _ecdf(ax, values)
    ax.set(xlabel=column, ylabel="Cumulative probability", title=f"ECDF of {column}")
    ax.grid(alpha=0.25)
    _save(fig, folder / f"{_filename(column)}_ecdf.png")


def plot_distributions(geometry_df, aerodynamics_df, cst_df, output_dir=output_dir):
    """Гистограммы и ECDF всех числовых столбцов; также режимы на профиль."""
    plot_dir = _directory(output_dir, "distributions")
    datasets = _datasets(geometry_df, aerodynamics_df, cst_df)
    for dataset_name, df in datasets.items():
        dataset_dir = _directory(plot_dir, dataset_name)
        numeric_df = df.select_dtypes(include="number")
        for column in numeric_df.columns:
            _distribution(numeric_df[column], column, dataset_dir)
    _distribution(aerodynamics_df.groupby("name").size(), "modes_per_profile", plot_dir)


def _coverage(x, y, xname, yname, path):
    """Двумерная гистограмма: цвет — количество наблюдений в ячейке."""
    fig, ax = plt.subplots(figsize=(10, 6))
    counts, xedges, yedges = np.histogram2d(x, y, bins=BINS)
    # Пустые ячейки маскируем: log(0) не определён.
    image = ax.pcolormesh(xedges, yedges, np.ma.masked_equal(counts.T, 0),
                          norm=LogNorm(vmin=1, vmax=max(2, counts.max())), shading="auto")
    fig.colorbar(image, ax=ax, label="Number of observations")
    ax.set(xlabel=xname, ylabel=yname, title=f"Coverage: {xname} / {yname}")
    _save(fig, path)


def plot_coverage(geometry_df, aerodynamics_df, output_dir=output_dir):
    """Карты покрытия выбранных пар параметров, на всех наблюдениях."""
    folder = _directory(output_dir, "coverage")
    aero_pairs = [("Re", "alpha"), ("CL", "CD"), ("CL", "CM"),
                  ("Re", "CL"), ("Re", "CD"), ("alpha", "CL"), ("alpha", "CD")]
    for x, y in aero_pairs:
        _coverage(aerodynamics_df[x], aerodynamics_df[y], x, y, folder / f"{x}_{y}.png")
    # Геометрическая пара: одна строка на профиль, без повторения по режимам.
    _coverage(geometry_df["max_thickness"], geometry_df["max_thickness_x"],
              "max_thickness", "max_thickness_x", folder / "thickness_position.png")
    # map сопоставляет толщину каждому режиму без копирования всей таблицы.
    thickness = aerodynamics_df["name"].map(geometry_df.set_index("name")["max_thickness"])
    for y in ("CL", "CD"):
        _coverage(thickness, aerodynamics_df[y], "max_thickness", y, folder / f"thickness_{y}.png")


def plot_outliers(geometry_df, aerodynamics_df, cst_df, output_dir=output_dir, violin_sample=20000):
    """Boxplot по всем данным и Violin plot по ограниченной подвыборке."""
    folder = _directory(output_dir, "outliers")
    for name, df in _datasets(geometry_df, aerodynamics_df, cst_df).items():
        sub = _directory(folder, name)
        for column in df.select_dtypes(include="number").columns:
            values = df[column]
            # Квартили и границы 1.5 IQR определяются по полному набору.
            fig, ax = plt.subplots(figsize=(7, 6))
            # Если выбросов много, их изображение тоже может быть дорогим.
            # Их число сохраняем в заголовке; крайние точки не рисуем.
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
            sns.boxplot(y=values, whis=1.5, showfliers=False, color="C0", ax=ax)
            ax.set(title=f"{column}: {outliers} outside 1.5 IQR (not drawn)", ylabel=column)
            _save(fig, sub / f"{_filename(column)}_box.png")
            # KDE требует больше вычислений, поэтому ограничиваем выборку.
            sample = values.sample(n=violin_sample, random_state=RANDOM_STATE) if len(values) > violin_sample else values
            fig, ax = plt.subplots(figsize=(7, 6))
            sns.violinplot(y=sample, inner="box", cut=0, color="C0", ax=ax)
            ax.set(title=f"{column}: KDE, n={len(sample)}", ylabel=column)
            _save(fig, sub / f"{_filename(column)}_violin.png")


def plot_correlations(geometry_df, aerodynamics_df, cst_df, output_dir=output_dir):
    """Pearson и Spearman: три таблицы и совместная геометрия-аэродинамика."""
    folder = _directory(output_dir, "correlations")
    # many_to_one предотвращает размножение строк при повторяющемся name.
    combined = aerodynamics_df[["name", *AERO_COLUMNS]].merge(
        geometry_df[["name", *GEOMETRY_COLUMNS]], on="name", validate="many_to_one")
    datasets = _datasets(geometry_df, aerodynamics_df, cst_df)
    datasets["combined"] = combined
    for name, df in datasets.items():
        numeric = df.select_dtypes(include="number")
        for method in ("pearson", "spearman"):
            corr = numeric.corr(method=method)
            # Постоянные признаки дают NaN: не подменяем их нулём.
            corr.to_csv(folder / f"{name}_{method}.csv", encoding="utf-8")
            fig, ax = plt.subplots(figsize=(14, 12))
            sns.heatmap(corr, vmin=-1, vmax=1, center=0, cmap="coolwarm",
                        annot=True, fmt=".2f", square=True, ax=ax)
            ax.set_title(f"{name}: {method} correlation")
            _save(fig, folder / f"{name}_{method}.png")


def plot_pca(cst_df, geometry_df, output_dir=output_dir):
    """PCA стандартизированных коэффициентов CST (одна строка на профиль)."""
    folder = _directory(output_dir, "pca")
    x = StandardScaler().fit_transform(cst_df[CST_COLUMNS])
    if len(x) < 2 or not np.any(np.var(x, axis=0) > 0):
        warnings.warn("PCA: недостаточно различающихся профилей")
        return
    model = PCA()
    z = model.fit_transform(x)
    # reindex восстанавливает тот же порядок профилей, что и у CST.
    geom = geometry_df.set_index("name").reindex(cst_df["name"])
    for i, j, feature in [(0, 1, "max_thickness"), (0, 1, "max_thickness_x"),
                          (0, 1, "max_camber"), (0, 1, "area"), (1, 2, "max_thickness")]:
        if j >= z.shape[1]:
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        image = ax.scatter(z[:, i], z[:, j], c=geom[feature].to_numpy(), s=14, alpha=0.75)
        fig.colorbar(image, ax=ax, label=feature)
        ax.set(xlabel=f"PC{i+1}", ylabel=f"PC{j+1}", title=f"CST PCA / {feature}")
        _save(fig, folder / f"PC{i+1}_PC{j+1}_{feature}.png")
    ratios = model.explained_variance_ratio_
    numbers = np.arange(1, len(ratios) + 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(numbers, ratios)
    ax.set(xlabel="Principal component", ylabel="Explained variance ratio")
    _save(fig, folder / "explained_variance.png")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(numbers, np.cumsum(ratios), marker="o")
    for threshold in (0.90, 0.95, 0.99):
        ax.axhline(threshold, linestyle="--", label=f"{threshold:.0%}")
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance", ylim=(0, 1.03))
    ax.legend()
    _save(fig, folder / "cumulative_variance.png")
    pd.DataFrame({"component": numbers, "variance_ratio": ratios,
                  "cumulative_ratio": np.cumsum(ratios)}).to_csv(folder / "variance.csv", index=False)


def plot_diversity(cst_df, output_dir=output_dir):
    """Попарные и ближайшие расстояния в стандартизированном CST."""
    folder = _directory(output_dir, "diversity")
    x = StandardScaler().fit_transform(cst_df[CST_COLUMNS])
    if len(x) < 2:
        warnings.warn("Diversity: требуется минимум два профиля")
        return
    # pdist хранит только уникальные пары; не включает расстояния до себя.
    pair_distances = distance.pdist(x, metric="euclidean")
    _distribution(pair_distances, "pairwise_CST_distance", folder)
    # Запрашиваем двух соседей, включая саму точку. Второе расстояние — NND.
    nearest = cKDTree(x).query(x, k=2)[0][:, 1]
    _distribution(nearest, "nearest_CST_distance", folder)
    pd.DataFrame({"name": cst_df["name"], "nearest_distance": nearest}).to_csv(folder / "nearest.csv", index=False)
    # Матрица N x N: для ~1600 профилей занимает около 20.5 MB (float64).
    matrix = distance.squareform(pair_distances)
    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(matrix, interpolation="nearest", aspect="equal")
    fig.colorbar(image, ax=ax, label="Standardized CST distance")
    ax.set(xlabel="Profile index", ylabel="Profile index", title="Pairwise distance matrix")
    _save(fig, folder / "distance_matrix.png")
    # Порядок индексов в матрице соответствует строкам CST.
    pd.DataFrame({"index": np.arange(len(x)), "name": cst_df["name"]}).to_csv(folder / "matrix_index.csv", index=False)


def plot_inverse_ambiguity(geometry_df, aerodynamics_df, cst_df, output_dir=output_dir,
                           query_count=10000, max_neighbors=256):
    """Ищет близкие требования у РАЗНЫХ профилей, не формируя матрицу M x M.

    Поиск точный среди k ближайших; если другой профиль не найден в пределах
    max_neighbors, запрос пропускается, а число пропусков сохраняется.
    """
    folder = _directory(output_dir, "inverse_ambiguity")
    if query_count < 1 or max_neighbors < 2:
        raise ValueError("query_count >= 1, max_neighbors >= 2")
    if len(cst_df) < 2:
        warnings.warn("Ambiguity: требуется минимум два профиля")
        return
    # Числовые индексы заменяют повторяющиеся строки имён при поиске.
    profile_index = pd.Series(np.arange(len(cst_df)), index=cst_df["name"])
    ids = aerodynamics_df["name"].map(profile_index).to_numpy(dtype=int)
    geom = geometry_df.set_index("name").reindex(cst_df["name"])
    u = np.column_stack((aerodynamics_df[["Re", "alpha", "CL", "CM"]].to_numpy(dtype=float),
                         geom[["max_thickness", "max_thickness_x"]].to_numpy(dtype=float)[ids]))
    u = StandardScaler().fit_transform(u)
    v = StandardScaler().fit_transform(cst_df[CST_COLUMNS])
    cd = aerodynamics_df["CD"].to_numpy(dtype=float)
    tree = cKDTree(u)
    rng = np.random.default_rng(RANDOM_STATE)
    queries = rng.choice(len(u), size=min(query_count, len(u)), replace=False)
    k = min(max_neighbors, len(u))
    records = []
    # Обработка блоками ограничивает память массива соседей.
    for start in range(0, len(queries), 256):
        q = queries[start:start + 256]
        d, neighbors = tree.query(u[q], k=k)
        different = ids[neighbors] != ids[q, None]
        found = different.any(axis=1)
        positions = different.argmax(axis=1)[found]
        rows = np.flatnonzero(found)
        a, b = q[found], neighbors[rows, positions]
        for i, j, d_input in zip(a, b, d[rows, positions]):
            records.append((int(i), int(j), cst_df["name"].iloc[ids[i]], cst_df["name"].iloc[ids[j]],
                            float(d_input), float(np.linalg.norm(v[ids[i]] - v[ids[j]])), abs(cd[i] - cd[j])))
    pairs = pd.DataFrame(records, columns=["row_i", "row_j", "profile_i", "profile_j", "input_distance", "CST_distance", "delta_CD"])
    pairs.to_csv(folder / "pairs.csv", index=False)
    summary = {"query_count": int(len(queries)), "found": len(pairs),
               "not_found": int(len(queries) - len(pairs)), "neighbors_limit": k,
               "input_columns": INPUT_COLUMNS}
    (folder / "search_summary.json").write_text(json.dumps(summary, indent=4), encoding="utf-8")
    if pairs.empty:
        warnings.warn("Ambiguity: другой профиль не найден; увеличьте max_neighbors")
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.scatter(pairs["input_distance"], pairs["CST_distance"], c=pairs["delta_CD"], s=12, alpha=0.65)
    fig.colorbar(image, ax=ax, label="Absolute difference in CD")
    ax.set(xlabel="Standardized requirement distance", ylabel="Standardized CST distance",
           title=f"Inverse ambiguity: {len(pairs)}/{len(queries)} queries")
    _save(fig, folder / "inverse_ambiguity.png")


def plot_dataset_comparison(train, validation, test, output_dir=output_dir):
    """Сравнивает готовые разделы; каждый — кортеж (geometry_df, aerodynamics_df, cst_df).

    Не создаёт разбиение самостоятельно. Scaler и PCA обучаются только на train.
    """
    folder = _directory(output_dir, "dataset_comparison")
    splits = {"train": train, "validation": validation, "test": test}
    for tables in splits.values():
        _validate_tables(*tables)
    names = [set(tables[0]["name"]) for tables in splits.values()]
    if names[0] & names[1] or names[0] & names[2] or names[1] & names[2]:
        raise ValueError("Train, Validation, Test содержат одинаковые имена профилей")
    # Сравниваем все признаки в одинаковых интервалах и на одинаковых осях.
    for table_id, category, columns in [(0, "geometry", GEOMETRY_COLUMNS),
                                        (1, "aerodynamics", AERO_COLUMNS), (2, "cst", CST_COLUMNS)]:
        sub = _directory(folder, category)
        for col in columns:
            arrays = {name: tables[table_id][col].to_numpy(dtype=float) for name, tables in splits.items()}
            low, high = min(x.min() for x in arrays.values()), max(x.max() for x in arrays.values())
            if low == high:
                low, high = low - 0.5, high + 0.5
            edges = np.linspace(low, high, BINS + 1)
            fig, ax = plt.subplots(figsize=(10, 6))
            for name, x in arrays.items():
                ax.stairs(np.histogram(x, bins=edges)[0] / len(x), edges, label=name)
            ax.set(xlabel=col, ylabel="Probability")
            ax.legend()
            _save(fig, sub / f"{_filename(col)}_hist.png")
            fig, ax = plt.subplots(figsize=(10, 6))
            for name, x in arrays.items():
                _ecdf(ax, x, label=name)
            ax.set(xlabel=col, ylabel="Cumulative probability")
            ax.legend()
            _save(fig, sub / f"{_filename(col)}_ecdf.png")
    # Общие границы ячеек и общая цветовая шкала для относительных частот Re-alpha.
    re_all = [tables[1]["Re"] for tables in splits.values()]
    alpha_all = [tables[1]["alpha"] for tables in splits.values()]
    edges_re = np.histogram_bin_edges([min(s.min() for s in re_all), max(s.max() for s in re_all)], bins=BINS)
    edges_alpha = np.histogram_bin_edges([min(s.min() for s in alpha_all), max(s.max() for s in alpha_all)], bins=BINS)
    grids = {name: np.histogram2d(t[1]["Re"], t[1]["alpha"], bins=(edges_re, edges_alpha))[0] / len(t[1]) for name, t in splits.items()}
    vmax = max(g.max() for g in grids.values())
    for name, grid in grids.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        image = ax.pcolormesh(edges_re, edges_alpha, grid.T, vmin=0, vmax=vmax, shading="auto")
        fig.colorbar(image, ax=ax, label="Fraction of modes")
        ax.set(xlabel="Re", ylabel="alpha", title=f"Coverage: {name}")
        _save(fig, folder / f"coverage_{name}.png")
    scaler = StandardScaler().fit(train[2][CST_COLUMNS])
    x_train = scaler.transform(train[2][CST_COLUMNS])
    tree = cKDTree(x_train)
    for name, tables in [("validation", validation), ("test", test)]:
        x = scaler.transform(tables[2][CST_COLUMNS])
        d = tree.query(x, k=1)[0]
        _distribution(d, f"{name}_to_train_distance", folder)
    if len(x_train) >= 2 and np.any(np.var(x_train, axis=0) > 0):
        model = PCA(n_components=2).fit(x_train)
        fig, ax = plt.subplots(figsize=(10, 6))
        for name, tables in splits.items():
            z = model.transform(scaler.transform(tables[2][CST_COLUMNS]))
            ax.scatter(z[:, 0], z[:, 1], label=name, s=12, alpha=0.65)
        ax.set(xlabel="PC1 (train basis)", ylabel="PC2 (train basis)")
        ax.legend()
        _save(fig, folder / "PCA_comparison.png")
    else:
        warnings.warn("PCA comparison: недостаточно различающихся обучающих профилей")


def visualization(geometry_df, aerodynamics_df, cst_df, output_dir=output_dir,
                  sections=None):
    """Управляет семью этапами визуализации; sections позволяет запускать по одному."""
    _validate_tables(geometry_df, aerodynamics_df, cst_df)
    # Сохраняем ссылки на функции; вызов выполняется только в цикле ниже.
    tasks = {
        "distributions": (plot_distributions, (geometry_df, aerodynamics_df, cst_df, output_dir)),
        "coverage": (plot_coverage, (geometry_df, aerodynamics_df, output_dir)),
        "outliers": (plot_outliers, (geometry_df, aerodynamics_df, cst_df, output_dir)),
        "correlations": (plot_correlations, (geometry_df, aerodynamics_df, cst_df, output_dir)),
        "pca": (plot_pca, (cst_df, geometry_df, output_dir)),
        "diversity": (plot_diversity, (cst_df, output_dir)),
        "inverse_ambiguity": (plot_inverse_ambiguity, (geometry_df, aerodynamics_df, cst_df, output_dir)),
    }
    selected = list(tasks) if sections is None else list(sections)
    if set(selected) - set(tasks):
        raise ValueError(f"Неизвестные этапы: {set(selected) - set(tasks)}")
    for name in tqdm(selected, desc="Статистическая визуализация", unit="этап"):
        function, arguments = tasks[name]
        function(*arguments)
