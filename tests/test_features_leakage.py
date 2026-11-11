import numpy as np
import pytest

from forecaster.evaluation.backtest import rolling_origin_folds
from forecaster.evaluation.run import evaluate_panel
from forecaster.models.baselines import historical_mean
from forecaster.models.intermittent import croston, sba, tsb

HORIZON = 14
N_FOLDS = 3
WINDOW = 120
FORECASTERS = {"croston": croston, "sba": sba, "tsb": tsb, "historical_mean": historical_mean}


def test_fold_forecasts_ignore_actuals_from_its_own_test_period(panel, series_ids):
    base = evaluate_panel(panel, series_ids, FORECASTERS, HORIZON, N_FOLDS, window=WINDOW)
    rng = np.random.default_rng(7)
    n = panel.shape[1]
    for fold_no, fold in enumerate(rolling_origin_folds(n, HORIZON, N_FOLDS)):
        changed = panel.copy()
        changed[:, fold.test_start :] = rng.integers(0, 500, size=(panel.shape[0], n - fold.test_start))
        other = evaluate_panel(changed, series_ids, FORECASTERS, HORIZON, N_FOLDS, window=WINDOW)

        mine = base[base["fold"] == fold_no].sort_values(["model", "series"]).reset_index(drop=True)
        theirs = other[other["fold"] == fold_no].sort_values(["model", "series"]).reset_index(drop=True)
        np.testing.assert_allclose(mine["pred_sum"].to_numpy(), theirs["pred_sum"].to_numpy())
        assert not np.allclose(mine["actual_sum"].to_numpy(), theirs["actual_sum"].to_numpy())


def test_forecasters_only_receive_pre_origin_windows(panel, series_ids):
    seen: list[int] = []

    def spy(y, horizon):
        seen.append(len(y))
        return np.zeros(horizon)

    evaluate_panel(panel, series_ids, {"spy": spy}, HORIZON, N_FOLDS, window=WINDOW)
    assert max(seen) <= WINDOW
    assert len(seen) == len(series_ids) * N_FOLDS


def test_shuffled_time_changes_order_sensitive_forecasts(panel, series_ids):
    rng = np.random.default_rng(11)
    shuffled = panel.copy()
    for row in shuffled:
        row[: -N_FOLDS * HORIZON] = rng.permutation(row[: -N_FOLDS * HORIZON])

    base = evaluate_panel(panel, series_ids, {"croston": croston}, HORIZON, N_FOLDS, window=WINDOW)
    scrambled = evaluate_panel(shuffled, series_ids, {"croston": croston}, HORIZON, N_FOLDS, window=WINDOW)
    assert not np.allclose(base["pred_sum"].to_numpy(), scrambled["pred_sum"].to_numpy())


def test_row_count_and_schema(panel, series_ids):
    rows = evaluate_panel(panel, series_ids, FORECASTERS, HORIZON, N_FOLDS, window=WINDOW)
    assert len(rows) == len(series_ids) * N_FOLDS * len(FORECASTERS)
    assert {"model", "fold", "series", "demand_class", "wape", "rmsse", "bias"} <= set(rows.columns)
    assert set(rows["demand_class"]) <= {"smooth", "erratic", "intermittent", "lumpy", "none"}


def test_mismatched_ids_raise(panel):
    with pytest.raises(ValueError):
        evaluate_panel(panel, ["only-one"], FORECASTERS, HORIZON, N_FOLDS)
