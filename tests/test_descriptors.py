import numpy as np
import pytest

from forecaster.features.descriptors import (
    adi,
    cv2,
    demand_class,
    describe,
    max_zero_run,
    time_since_last_sale,
)


def test_adi_is_mean_gap_between_demands():
    y = np.array([1.0, 0.0, 0.0, 2.0, 0.0, 3.0])
    assert adi(y) == pytest.approx((3 + 2) / 2)


def test_cv2_of_constant_sizes_is_zero():
    assert cv2(np.array([0.0, 4.0, 0.0, 4.0])) == pytest.approx(0.0)


def test_max_zero_run_and_time_since_last_sale():
    y = np.array([1.0, 0.0, 0.0, 0.0, 2.0, 0.0])
    assert max_zero_run(y) == 3
    assert time_since_last_sale(y) == 1


def test_no_demand_gives_nan_and_full_window_gap():
    y = np.zeros(12)
    assert np.isnan(adi(y))
    assert np.isnan(cv2(y))
    assert time_since_last_sale(y) == 12
    assert demand_class(y) == "none"


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        (np.array([1.0, 1.0, 1.0, 1.0]), "smooth"),
        (np.array([1.0, 1.0, 1.0, 10.0]), "erratic"),
        (np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0]), "intermittent"),
        (np.array([1.0, 0.0, 0.0, 0.0, 0.0, 10.0]), "lumpy"),
    ],
)
def test_syntetos_boylan_classes(y, expected):
    assert demand_class(y) == expected


def test_describe_returns_declared_keys_only():
    assert set(describe(np.array([0.0, 2.0, 0.0]))) == {"adi", "cv2", "max_zero_run", "time_since_last_sale"}
