import numpy as np
import pandas as pd
import pytest

from forecaster.data.retail import clean_sales, daily_demand_panel, select_series


def _frame(rows):
    return pd.DataFrame(
        rows,
        columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"],
    )


def test_cancellations_returns_and_non_products_are_dropped():
    raw = _frame(
        [
            ["489434", "85048", "x", 12, "2010-01-01 08:00", 6.95, 1.0, "UK"],
            ["C489435", "85048", "x", -12, "2010-01-01 09:00", 6.95, 1.0, "UK"],
            ["489436", "85048", "x", -3, "2010-01-01 09:00", 6.95, 1.0, "UK"],
            ["489437", "85048", "x", 5, "2010-01-01 09:00", 0.0, 1.0, "UK"],
            ["489438", "POST", "postage", 1, "2010-01-01 09:00", 18.0, 1.0, "UK"],
        ]
    )
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])
    cleaned = clean_sales(raw)
    assert cleaned["Quantity"].tolist() == [12]


def test_panel_has_zeros_for_days_without_sales_and_drops_last_day():
    sales = pd.DataFrame(
        {
            "StockCode": ["85048", "85048", "85048", "85048"],
            "InvoiceDate": pd.to_datetime(
                ["2010-01-01 08:00", "2010-01-01 09:00", "2010-01-03 10:00", "2010-01-04 06:00"]
            ),
            "Quantity": [2, 3, 7, 1],
        }
    )
    panel = daily_demand_panel(sales)
    assert list(panel.columns) == list(pd.date_range("2010-01-01", "2010-01-03", freq="D"))
    np.testing.assert_array_equal(panel.loc["85048"].to_numpy(), [5.0, 0.0, 7.0])


def test_select_series_uses_only_history_before_cutoff():
    values = np.zeros((3, 10))
    values[0, :4] = 1.0
    values[1, 6:] = 1.0
    chosen = select_series(values, min_active_days=3, max_series=10, seed=0, cutoff=5)
    assert chosen.tolist() == [0]


def test_select_series_sample_is_seeded_and_sorted():
    values = np.ones((20, 10))
    a = select_series(values, min_active_days=1, max_series=5, seed=3, cutoff=10)
    b = select_series(values, min_active_days=1, max_series=5, seed=3, cutoff=10)
    assert a.tolist() == b.tolist()
    assert a.tolist() == sorted(a.tolist())
    assert len(a) == 5
