import numpy as np
import pytest

from forecaster.evaluation.metrics import bias, rmsse, wape


def test_wape_known_value():
    assert wape(np.array([2.0, 0.0, 4.0]), np.array([1.0, 1.0, 4.0])) == pytest.approx(2 / 6)


def test_wape_is_nan_when_actuals_sum_to_zero():
    assert np.isnan(wape(np.zeros(3), np.ones(3)))


def test_rmsse_scale_uses_lag_one_naive_mse():
    y_train = np.array([1.0, 3.0, 2.0, 6.0])
    scale = np.mean(np.diff(y_train) ** 2)
    y_true = np.array([4.0, 4.0])
    y_pred = np.array([3.0, 3.0])
    expected = np.sqrt(np.mean((y_true - y_pred) ** 2) / scale)
    assert rmsse(y_true, y_pred, y_train) == pytest.approx(expected)


def test_rmsse_is_nan_for_constant_training_window():
    assert np.isnan(rmsse(np.array([1.0]), np.array([2.0]), np.full(10, 3.0)))


def test_bias_sign_and_zero_actuals():
    assert bias(np.array([2.0, 2.0]), np.array([3.0, 3.0])) == pytest.approx(0.5)
    assert bias(np.array([2.0, 2.0]), np.array([1.0, 1.0])) == pytest.approx(-0.5)
    assert np.isnan(bias(np.zeros(2), np.ones(2)))
