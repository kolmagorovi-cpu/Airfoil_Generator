from __future__ import annotations

import zipfile
import json
from pathlib import Path
import numpy as np
import tqdm
import copy
import torch
from torch.utils.data import DataLoader, Dataset

if __package__:
    from . import normalization
else:
    import normalization

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT/"ML"/"datasets"/"xfoil dataset"
DATASET_PATH = DATASET_DIR / "dataset.zip"
SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "geometry_split.json"
STATS_PATH = PROJECT_ROOT / "data" / "normalization" / "training_stats.json"
CST_COLUMNS = (
    [f"upper_weight_{i}" for i in range(8)]
    + [f"lower_weight_{i}" for i in range(8)]
    + ["leading_edge_weight", "TE_thickness"]
)
INPUT_COLUMNS = [*CST_COLUMNS, "Re", "alpha"]
TARGET_COLUMNS = ["CL", "CD", "CM"]


class AirfoilDataset(Dataset):
    """Пары (X, Y) на CPU: 20 входов и 3 цели, тип torch.float32.

    Статистики передаются снаружи и никогда не вычисляются в Dataset.
    Порядок строк соответствует переданным массивам.
    """

    def __init__(self, inputs: np.ndarray, targets: np.ndarray, stats: dict):
        if inputs.ndim != 2 or inputs.shape[1] != len(INPUT_COLUMNS):
            raise ValueError("Входы должны иметь форму (N, 20)")
        if targets.shape != (len(inputs), len(TARGET_COLUMNS)) or not len(inputs):
            raise ValueError("Цели должны иметь форму (N, 3), N > 0")
        self.stats = copy.deepcopy(stats)
        self.inputs = torch.tensor(
            normalization.transform_inputs(inputs, self.stats), dtype=torch.float32
        )
        self.targets = torch.tensor(
            normalization.transform_targets(targets, self.stats), dtype=torch.float32
        )
        if not (torch.isfinite(self.inputs).all() and torch.isfinite(self.targets).all()):
            raise ValueError("Нормализованные данные выходят за диапазон float32")

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.targets[index]


def _read_profile(
    archive: zipfile.ZipFile, entry: zipfile.ZipInfo, name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Извлечь готовые CST и расчётные режимы одного профиля."""
    try:
        with archive.open(entry) as file:
            profile = json.load(file)
        if profile["name"] != name:
            raise ValueError("Имя профиля не совпадает с именем файла")
        coefficients = profile["cst"]
        upper = _numeric(coefficients["upper_weights"], (8,))
        lower = _numeric(coefficients["lower_weights"], (8,))
        edge = _numeric([
            coefficients["leading_edge_weight"], coefficients["TE_thickness"]
        ], (2,))
        cst = np.concatenate((upper, lower, edge))
        modes = profile["xfoil"]
        if not isinstance(modes, list) or not modes:
            raise ValueError("Отсутствуют расчётные режимы")
        inputs = np.empty((len(modes), len(INPUT_COLUMNS)), dtype=np.float64)
        targets = np.empty((len(modes), len(TARGET_COLUMNS)), dtype=np.float64)
        inputs[:, :18] = cst
        for index, mode in enumerate(modes):
            inputs[index, -2:] = _numeric([mode["Re"], mode["alpha"]], (2,))
            # Формат архива: [CL, CD, CDp, CM, L/D]. Индекс CM равен 3.
            aero = mode["aerodynamics"]
            targets[index] = _numeric([aero[0], aero[1], aero[3]], (3,))
        if np.any(inputs[:, -2] <= 0) or np.any(targets[:, 1] <= 0):
            raise ValueError("Re и CD должны быть строго положительными")
        return cst, inputs, targets
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Некорректные данные профиля {name}: {exc}") from exc


def _numeric(values: object, shape: tuple[int, ...]) -> np.ndarray:
    """Проверить форму и конечность чисел без преобразования строк."""
    array = np.asarray(values)
    if array.shape != shape or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"Ожидаются конечные числа формы {shape}")
    return array.astype(np.float64)


def create_dataloaders(
    dataset_path: str | Path = DATASET_PATH,
    split_path: str | Path = SPLIT_PATH,
    *,
    batch_size: int = 256,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = False,
    stats_path: str | Path | None = STATS_PATH,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Прочитать dataset.zip и вернуть train_loader, val_loader, test_loader.

    Разбиение читается из JSON без повторного разделения. Все профили архива
    должны входить ровно в одну выборку. Статистики всегда вычисляются по train,
    сохраняются в stats_path (если не None) и доступны как loader.dataset.stats.
    Существующий stats_path перезаписывается. CST учитывается один раз на профиль.
    JSON читаются по одному профилю без распаковки на диск. Геометрия и
    пограничный слой не используются. Тензоры хранятся в памяти.
    Только train перемешивается; неполные последние пакеты сохраняются.
    На Windows вызов с num_workers > 0 следует помещать под защиту __main__.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size должен быть положительным целым числом")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers должен быть неотрицательным целым числом")
    with Path(split_path).open(encoding="utf-8") as file:
        saved = json.load(file)
    splits = {}
    seen = set()
    for name in ("train", "validation", "test"):
        profiles = saved.get(name)
        if (not isinstance(profiles, list) or not profiles
                or not all(isinstance(p, str) and p for p in profiles)):
            raise ValueError(f"Некорректный список профилей: {name}")
        if len(set(profiles)) != len(profiles) or seen.intersection(profiles):
            raise ValueError(f"Повтор профилей внутри выборки или между выборками: {name}")
        splits[name] = profiles
        seen.update(profiles)

    profile_splits = {profile: split for split, profiles in splits.items() for profile in profiles}
    blocks = {split: [] for split in splits}
    train_cst = []
    with zipfile.ZipFile(dataset_path, "r") as archive:
        members = {}
        for entry in archive.infolist():
            if entry.is_dir() or Path(entry.filename).suffix.lower() != ".json":
                continue
            name = Path(entry.filename).stem
            if name in members:
                raise ValueError(f"Повтор профиля в архиве: {name}")
            members[name] = entry
        if set(members) != seen:
            missing = sorted(seen - set(members))
            extra = sorted(set(members) - seen)
            raise ValueError(
                f"Состав архива не совпадает с разбиением: отсутствуют {missing}, лишние {extra}"
            )
        for name, entry in tqdm.tqdm(members.items(), desc="Чтение dataset.zip", unit="профиль"):
            cst, inputs, targets = _read_profile(archive, entry, name)
            split = profile_splits[name]
            blocks[split].append((inputs, targets))
            if split == "train":
                train_cst.append(cst)

    train_inputs = np.concatenate([x for x, _ in blocks["train"]])
    train_targets = np.concatenate([y for _, y in blocks["train"]])
    stats = normalization.fit(np.stack(train_cst), train_inputs[:, -2:], train_targets)
    datasets = [AirfoilDataset(train_inputs, train_targets, stats)]
    del train_inputs, train_targets
    blocks.pop("train")
    for split in ("validation", "test"):
        datasets.append(AirfoilDataset(
            np.concatenate([x for x, _ in blocks[split]]),
            np.concatenate([y for _, y in blocks[split]]), stats
        ))
        blocks.pop(split)
    if stats_path is not None:
        path = Path(stats_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        normalization.save_stats(stats, path)
    # Dataset хранит примеры, а DataLoader собирает из них пакеты для сети.
    loaders = []
    for index, dataset in enumerate(datasets):
        is_training = index == 0
        generator = torch.Generator().manual_seed(seed + index)
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=is_training,
            num_workers=num_workers, pin_memory=pin_memory,
            generator=generator,
        )
        loaders.append(loader)
    train_loader, val_loader, test_loader = loaders
    return train_loader, val_loader, test_loader
