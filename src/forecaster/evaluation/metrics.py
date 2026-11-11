from __future__ import annotations

import numpy as np


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted absolute percentage error; NaN when the actuals sum to zero."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def rmsse(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> float:
    """Root mean squared scaled error, scaled by the in-sample lag-1 naive MSE.

    NaN when the training window is constant, because the scale is zero.
    """
    y_train = np.asarray(y_train, dtype=float)
    if y_train.size < 2:
        raise ValueError("y_train needs at least two observations")
    scale = float(np.mean(np.diff(y_train) ** 2))
    if scale == 0:
        return float("nan")
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(diff**2) / scale))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Relative bias of total forecast volume; NaN when the actuals sum to zero."""
    total = float(np.sum(np.asarray(y_true, dtype=float)))
    if total == 0:
        return float("nan")
    return float((np.sum(np.asarray(y_pred, dtype=float)) - total) / total)
