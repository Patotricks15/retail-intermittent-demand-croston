from __future__ import annotations

from collections.abc import Callable

import numpy as np

ALPHA_GRID = (0.05, 0.1, 0.2, 0.3)
BETA_GRID = (0.05, 0.1, 0.2)


def _validate(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("expected a non-empty 1-D demand window")
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("demand must be finite and non-negative")
    return y


def croston_path(y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Croston recursion: one-step fitted values and the flat forecast level.

    Size and interval are smoothed only at demand occurrences. The forecast is
    size / interval, where the interval is smoothed from the observed gaps.
    """
    n = y.size
    demand = y > 0
    n_demand = int(demand.sum())
    fitted = np.zeros(n)
    if n_demand == 0:
        return fitted, 0.0
    size = float(y[demand].mean())
    interval = n / n_demand
    gap = 1.0
    for t in range(n):
        fitted[t] = size / interval
        if demand[t]:
            size = alpha * y[t] + (1.0 - alpha) * size
            interval = alpha * gap + (1.0 - alpha) * interval
            gap = 1.0
        else:
            gap += 1.0
    return fitted, size / interval


def tsb_path(y: np.ndarray, alpha: float, beta: float) -> tuple[np.ndarray, float]:
    """TSB recursion: demand probability is updated every period, size on demand."""
    n = y.size
    demand = y > 0
    n_demand = int(demand.sum())
    fitted = np.zeros(n)
    if n_demand == 0:
        return fitted, 0.0
    prob = n_demand / n
    size = float(y[demand].mean())
    for t in range(n):
        fitted[t] = prob * size
        prob = beta * float(demand[t]) + (1.0 - beta) * prob
        if demand[t]:
            size = alpha * y[t] + (1.0 - alpha) * size
    return fitted, prob * size


def _fit_forecast(
    y: np.ndarray,
    horizon: int,
    path: Callable[..., tuple[np.ndarray, float]],
    grid: tuple[tuple[float, ...], ...],
    adjust: Callable[[tuple[float, ...]], float] = lambda _: 1.0,
) -> np.ndarray:
    """Choose smoothing parameters by in-sample one-step MSE and forecast flat.

    Parameters are fitted on ``y`` only, which is the training window. ``adjust``
    scales the method output for variants such as SBA.
    """
    y = _validate(y)
    if horizon < 1:
        raise ValueError("horizon must be positive")
    best_mse = np.inf
    best_level = 0.0
    for params in grid:
        scale = adjust(params)
        fitted, level = path(y, *params)
        mse = float(np.mean((y - scale * fitted) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_level = scale * level
    return np.full(horizon, best_level)


def croston(y: np.ndarray, horizon: int) -> np.ndarray:
    return _fit_forecast(y, horizon, croston_path, tuple((a,) for a in ALPHA_GRID))


def sba(y: np.ndarray, horizon: int) -> np.ndarray:
    """Syndetos-Boylan-Assessment correction: Croston scaled by (1 - alpha / 2)."""
    return _fit_forecast(
        y,
        horizon,
        croston_path,
        tuple((a,) for a in ALPHA_GRID),
        adjust=lambda params: 1.0 - params[0] / 2.0,
    )


def tsb(y: np.ndarray, horizon: int) -> np.ndarray:
    return _fit_forecast(
        y,
        horizon,
        tsb_path,
        tuple((a, b) for a in ALPHA_GRID for b in BETA_GRID),
    )
