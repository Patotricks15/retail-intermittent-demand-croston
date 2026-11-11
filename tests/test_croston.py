import numpy as np
import pytest

from forecaster.models.baselines import historical_mean, moving_average
from forecaster.models.intermittent import ALPHA_GRID as ALPHA, croston, croston_path, sba, tsb, tsb_path


def test_croston_on_constant_daily_demand_forecasts_that_level():
    y = np.full(60, 4.0)
    fc = croston(y, horizon=5)
    np.testing.assert_allclose(fc, 4.0)


def test_croston_path_matches_hand_computation():
    y = np.array([0.0, 4.0, 0.0, 0.0, 6.0])
    alpha = 0.5
    fitted, level = croston_path(y, alpha)
    size = 5.0
    interval = 5 / 2
    gap = 1.0
    expected_fitted = []
    for t in range(y.size):
        expected_fitted.append(size / interval)
        if y[t] > 0:
            size = alpha * y[t] + (1 - alpha) * size
            interval = alpha * gap + (1 - alpha) * interval
            gap = 1.0
        else:
            gap += 1.0
    np.testing.assert_allclose(fitted, expected_fitted)
    assert level == pytest.approx(size / interval)


def test_sba_is_croston_scaled_by_one_minus_half_alpha():
    y = np.array([0.0, 3.0, 0.0, 0.0, 5.0, 0.0, 2.0] * 8)
    fc_croston = croston(y, horizon=1)[0]
    fc_sba = sba(y, horizon=1)[0]
    ratio = fc_sba / fc_croston
    assert any(ratio == pytest.approx(1 - a / 2) for a in ALPHA)


def test_tsb_probability_decays_without_demand():
    y = np.concatenate([np.ones(20), np.zeros(200)])
    _, level_long_gap = tsb_path(y, alpha=0.1, beta=0.2)
    _, level_recent = tsb_path(np.concatenate([np.zeros(100), np.ones(20)]), alpha=0.1, beta=0.2)
    assert level_long_gap < level_recent


def test_all_zero_window_forecasts_zero():
    y = np.zeros(30)
    for method in (croston, sba, tsb):
        np.testing.assert_array_equal(method(y, horizon=7), np.zeros(7))


def test_historical_mean_and_moving_average_baselines():
    y = np.arange(1.0, 101.0)
    np.testing.assert_allclose(historical_mean(y, 3), np.full(3, 50.5))
    np.testing.assert_allclose(moving_average(y, 2, window=4), np.full(2, 98.5))


@pytest.mark.parametrize("bad", [np.array([]), np.array([1.0, -1.0]), np.array([1.0, np.nan])])
def test_invalid_demand_raises(bad):
    with pytest.raises(ValueError):
        croston(bad, horizon=3)


def test_forecasts_are_non_negative_and_finite(panel):
    for series in panel:
        for method in (croston, sba, tsb):
            fc = method(series[:300], horizon=28)
            assert fc.shape == (28,)
            assert np.all(np.isfinite(fc))
            assert np.all(fc >= 0)
