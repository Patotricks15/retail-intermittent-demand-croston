from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from forecaster.evaluation.backtest import rolling_origin_folds
from forecaster.evaluation.metrics import bias, rmsse, wape
from forecaster.features.descriptors import demand_class

Forecaster = Callable[[np.ndarray, int], np.ndarray]


def evaluate_panel(
    values: np.ndarray,
    series_ids: Sequence[str],
    forecasters: Mapping[str, Forecaster],
    horizon: int,
    n_folds: int,
    window: int | None = None,
) -> pd.DataFrame:
    """Return one row per (model, fold, series) with the error components.

    Each forecaster receives only the training window of its fold, truncated to
    ``window`` periods when given. Test actuals are never passed to a model.
    """
    if values.shape[0] != len(series_ids):
        raise ValueError("series_ids must match the number of rows in values")
    rows: list[dict] = []
    for fold_no, fold in enumerate(rolling_origin_folds(values.shape[1], horizon, n_folds)):
        start = 0 if window is None else max(0, fold.train_end - window)
        for row, sid in enumerate(series_ids):
            train = values[row, start : fold.train_end]
            actual = values[row, fold.test_start : fold.test_end]
            cls = demand_class(train)
            for name, forecast in forecasters.items():
                pred = np.asarray(forecast(train, horizon), dtype=float)
                if pred.shape != (horizon,) or not np.all(np.isfinite(pred)) or np.any(pred < 0):
                    raise ValueError(f"{name} returned an invalid forecast in fold {fold_no}")
                rows.append(
                    {
                        "model": name,
                        "fold": fold_no,
                        "series": sid,
                        "demand_class": cls,
                        "actual_sum": float(actual.sum()),
                        "pred_sum": float(pred.sum()),
                        "abs_err_sum": float(np.abs(actual - pred).sum()),
                        "wape": wape(actual, pred),
                        "rmsse": rmsse(actual, pred, train),
                        "bias": bias(actual, pred),
                    }
                )
    return pd.DataFrame(rows)


def summarize_folds(rows: pd.DataFrame, group_cols: Sequence[str] = ("model",)) -> pd.DataFrame:
    """Panel-level WAPE and bias per fold, plus mean RMSSE over series.

    WAPE and bias are computed from summed components, so high-volume series
    weigh more than low-volume ones. RMSSE is averaged over series with a
    defined scale.
    """
    keys = [*group_cols, "fold"]
    grouped = rows.groupby(keys, sort=True)
    out = grouped.apply(
        lambda g: pd.Series(
            {
                "wape_panel": g["abs_err_sum"].sum() / g["actual_sum"].sum(),
                "bias_panel": (g["pred_sum"].sum() - g["actual_sum"].sum()) / g["actual_sum"].sum(),
                "rmsse_mean": g["rmsse"].mean(),
                "n_series": int(g["series"].nunique()),
            }
        ),
        include_groups=False,
    )
    return out.reset_index()
