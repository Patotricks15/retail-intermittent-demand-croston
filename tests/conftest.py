import numpy as np
import pandas as pd
import pytest


def make_intermittent_panel(n_series: int = 12, n_days: int = 420, seed: int = 0) -> np.ndarray:
    """Synthetic daily sales with varied occurrence probabilities and lognormal sizes."""
    rng = np.random.default_rng(seed)
    probs = rng.uniform(0.1, 0.6, size=n_series)
    values = np.zeros((n_series, n_days))
    for i, p in enumerate(probs):
        occurs = rng.random(n_days) < p
        sizes = np.round(rng.lognormal(mean=1.0, sigma=0.6, size=n_days)) + 1.0
        values[i] = np.where(occurs, sizes, 0.0)
    return values


@pytest.fixture
def panel() -> np.ndarray:
    return make_intermittent_panel()


@pytest.fixture
def series_ids(panel) -> list[str]:
    return [f"S{i:03d}" for i in range(panel.shape[0])]


@pytest.fixture
def daily_index() -> pd.DatetimeIndex:
    return pd.date_range("2010-01-01", periods=420, freq="D")
