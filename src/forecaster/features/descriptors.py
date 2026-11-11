from __future__ import annotations

import numpy as np

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


def _validate(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("expected a non-empty 1-D demand window")
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("demand must be finite and non-negative")
    return y


def adi(y: np.ndarray) -> float:
    """Average inter-demand interval in periods; NaN without demand."""
    y = _validate(y)
    idx = np.flatnonzero(y > 0)
    if idx.size == 0:
        return float("nan")
    if idx.size == 1:
        return float(y.size)
    return float(np.mean(np.diff(idx)))


def cv2(y: np.ndarray) -> float:
    """Squared coefficient of variation of non-zero demand sizes; NaN without demand."""
    y = _validate(y)
    sizes = y[y > 0]
    if sizes.size == 0:
        return float("nan")
    return float((np.std(sizes) / np.mean(sizes)) ** 2)


def max_zero_run(y: np.ndarray) -> int:
    """Longest run of consecutive zero-demand periods in the window."""
    y = _validate(y)
    best = run = 0
    for value in y:
        run = run + 1 if value == 0 else 0
        best = max(best, run)
    return best


def time_since_last_sale(y: np.ndarray) -> int:
    """Periods between the last demand and the end of the window (window length if none)."""
    y = _validate(y)
    idx = np.flatnonzero(y > 0)
    if idx.size == 0:
        return int(y.size)
    return int(y.size - 1 - idx[-1])


def describe(y: np.ndarray) -> dict[str, float]:
    """Return every declared descriptor for one training window."""
    return {
        "adi": adi(y),
        "cv2": cv2(y),
        "max_zero_run": float(max_zero_run(y)),
        "time_since_last_sale": float(time_since_last_sale(y)),
    }


def demand_class(y: np.ndarray) -> str:
    """Syntetos-Boylan demand class of a training window."""
    y = _validate(y)
    if not np.any(y > 0):
        return "none"
    intermittent = adi(y) >= ADI_CUTOFF
    erratic = cv2(y) >= CV2_CUTOFF
    if intermittent:
        return "lumpy" if erratic else "intermittent"
    return "erratic" if erratic else "smooth"
