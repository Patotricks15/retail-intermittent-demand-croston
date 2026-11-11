from __future__ import annotations

import numpy as np


def historical_mean(y: np.ndarray, horizon: int) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        raise ValueError("empty training window")
    return np.full(horizon, float(y.mean()))


def moving_average(y: np.ndarray, horizon: int, window: int = 28) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        raise ValueError("empty training window")
    return np.full(horizon, float(y[-window:].mean()))
