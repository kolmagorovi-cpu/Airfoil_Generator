"""Stateless NumPy normalization using training-set statistics.

Input columns: [CST..., Re, alpha]; target columns: [CL, CD, CM].
Re and CD use natural logarithms. CST column order is defined by the caller
and must remain identical in fit and subsequent transformations.
Only fit accepts training data; reuse its statistics for validation and test.
"""

import json

import numpy as np


def _array(values: np.ndarray, name: str, dimensions: tuple) -> np.ndarray:
    """Validate real, finite data and return an independent float64 array."""
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray")
    if values.ndim not in dimensions or values.shape[-1] == 0:
        raise ValueError(f"{name} must have dimensions {dimensions} and columns")
    if values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite real numbers")
    return values.astype(np.float64, copy=True)


def _parameters(stats: dict, section: str) -> tuple:
    """Read and validate a section of the plain statistics dictionary."""
    names = ("CST", "Re", "alpha") if section == "inputs" else ("CL", "CD", "CM")
    means, stds = [], []
    try:
        for name in names:
            pair = stats[section][name]
            mean = np.asarray(pair["mean"])
            std = np.asarray(pair["std"])
            ndim = 1 if name == "CST" else 0
            if mean.ndim != ndim or std.shape != mean.shape or mean.size == 0:
                raise ValueError(f"Invalid shape for {section}.{name}")
            if mean.dtype.kind not in "iuf" or std.dtype.kind not in "iuf":
                raise ValueError(f"Invalid numeric values for {section}.{name}")
            if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
                raise ValueError(f"Non-finite statistics for {section}.{name}")
            if np.any(std <= 0):
                raise ValueError(f"std must be positive for {section}.{name}")
            means.extend(mean.reshape(-1).tolist())
            stds.extend(std.reshape(-1).tolist())
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid statistics structure for {section}") from exc
    return np.asarray(means, dtype=float), np.asarray(stds, dtype=float)


def fit(cst: np.ndarray, flow: np.ndarray, targets: np.ndarray) -> dict:
    """Compute population statistics (ddof=0) from training data only.

    cst has shape (n_unique_geometries, n_cst); flow has shape (n_samples, 2)
    with columns [Re, alpha]; targets has shape (n_samples, 3) with columns
    [CL, CD, CM]. The caller supplies one CST row per unique geometry.
    Zero standard deviations are replaced by 1. CST statistics are lists;
    all other statistics are Python floats, ready for JSON serialization.
    """
    cst = _array(cst, "cst", (2,))
    flow = _array(flow, "flow", (2,))
    targets = _array(targets, "targets", (2,))
    if flow.shape[1] != 2 or targets.shape[1] != 3:
        raise ValueError("flow must have 2 columns and targets must have 3")
    if any(values.shape[0] == 0 for values in (cst, flow, targets)):
        raise ValueError("Training arrays must not be empty")
    if flow.shape[0] != targets.shape[0]:
        raise ValueError("flow and targets must have the same number of rows")
    if np.any(flow[:, 0] <= 0) or np.any(targets[:, 1] <= 0):
        raise ValueError("Re and CD must be strictly positive")
    flow[:, 0] = np.log(flow[:, 0])
    targets[:, 1] = np.log(targets[:, 1])

    stats = {"inputs": {}, "targets": {}}
    for section, name, values in (
        ("inputs", "CST", cst),
        ("inputs", "Re", flow[:, 0]),
        ("inputs", "alpha", flow[:, 1]),
        ("targets", "CL", targets[:, 0]),
        ("targets", "CD", targets[:, 1]),
        ("targets", "CM", targets[:, 2]),
    ):
        mean = np.mean(values, axis=0)
        std = np.std(values, axis=0, ddof=0)
        std = np.where(std == 0, 1.0, std)
        stats[section][name] = {"mean": mean.tolist(), "std": std.tolist()}
    _parameters(stats, "inputs")
    _parameters(stats, "targets")
    return stats


def _transform(values: np.ndarray, stats: dict, section: str, inverse: bool) -> np.ndarray:
    """Apply a transformation without mutating data or statistics."""
    result = _array(values, section, (1, 2))
    mean, std = _parameters(stats, section)
    if result.shape[-1] != mean.size:
        raise ValueError(f"{section} must have {mean.size} columns")
    log_index = -2 if section == "inputs" else 1
    if not inverse and np.any(result[..., log_index] <= 0):
        name = "Re" if section == "inputs" else "CD"
        raise ValueError(f"{name} must be strictly positive")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if inverse:
                result = result * std + mean
                result[..., log_index] = np.exp(result[..., log_index])
                if np.any(result[..., log_index] == 0):
                    raise ValueError("Inverse logarithm underflowed to zero")
            else:
                result[..., log_index] = np.log(result[..., log_index])
                result = (result - mean) / std
    except FloatingPointError as exc:
        raise ValueError("Transformation exceeded the float64 numeric range") from exc
    return result


def transform_inputs(X: np.ndarray, stats: dict) -> np.ndarray:
    """Normalize [CST..., Re, alpha], preserving the 1D or 2D shape.

    Returns a new float64 array. Re must be positive; all values must be finite.
    """
    return _transform(X, stats, "inputs", inverse=False)


def transform_targets(Y: np.ndarray, stats: dict) -> np.ndarray:
    """Normalize [CL, CD, CM], preserving shape; CD must be positive."""
    return _transform(Y, stats, "targets", inverse=False)


def inverse_inputs(X: np.ndarray, stats: dict) -> np.ndarray:
    """Restore [CST..., Re, alpha] from normalized 1D or 2D data."""
    return _transform(X, stats, "inputs", inverse=True)


def inverse_targets(Y: np.ndarray, stats: dict) -> np.ndarray:
    """Restore physical [CL, CD, CM] from normalized 1D or 2D data."""
    return _transform(Y, stats, "targets", inverse=True)


def save_stats(stats: dict, path: str) -> None:
    """Validate and save statistics as UTF-8 JSON; accepts str or Path paths.

    The parent directory must exist. An existing file is overwritten.
    """
    _parameters(stats, "inputs")
    _parameters(stats, "targets")
    payload = json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8") as file:
        file.write(payload + "\n")


def load_stats(path: str) -> dict:
    """Load and validate statistics from JSON; accepts str or Path paths."""
    with open(path, encoding="utf-8") as file:
        stats = json.load(file)
    _parameters(stats, "inputs")
    _parameters(stats, "targets")
    return stats
