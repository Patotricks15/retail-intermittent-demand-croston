from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("Invoice", "StockCode", "Quantity", "InvoiceDate", "Price")


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Read the Online Retail II CSV (latin-1 encoded) and check its columns."""
    frame = pd.read_csv(
        path,
        encoding="latin-1",
        dtype={"Invoice": str, "StockCode": str},
        parse_dates=["InvoiceDate"],
    )
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return frame


def clean_sales(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep positive sales of product lines.

    Cancellation invoices (starting with ``C``), non-positive quantities, and
    non-positive prices are dropped. Product codes start with five digits; other
    StockCodes (postage, fees, adjustments) are not products and are dropped.
    """
    invoice = frame["Invoice"].astype(str)
    is_product = frame["StockCode"].astype(str).str.match(r"^\d{5}")
    keep = (
        ~invoice.str.startswith("C")
        & (frame["Quantity"] > 0)
        & (frame["Price"] > 0)
        & is_product
    )
    return frame.loc[keep, ["StockCode", "InvoiceDate", "Quantity"]]


def daily_demand_panel(sales: pd.DataFrame) -> pd.DataFrame:
    """Return a SKU-by-day matrix of units sold, with zeros on days without sales.

    The final calendar day in the file is dropped because it is usually partial.
    """
    days = sales["InvoiceDate"].dt.normalize()
    first, last = days.min(), days.max()
    complete = days < last
    kept = sales.loc[complete].assign(day=days[complete])
    table = kept.groupby(["StockCode", "day"])["Quantity"].sum().unstack(fill_value=0)
    calendar = pd.date_range(first, last - pd.Timedelta(days=1), freq="D")
    return table.reindex(columns=calendar, fill_value=0).astype(float)


def select_series(
    values: np.ndarray,
    min_active_days: int,
    max_series: int,
    seed: int,
    cutoff: int,
) -> np.ndarray:
    """Pick SKU row indices using only the history before ``cutoff``.

    Eligibility is decided on pre-test history so that test-period activity does
    not influence which series are evaluated. The sample is seeded and sorted.
    """
    active = (values[:, :cutoff] > 0).sum(axis=1)
    eligible = np.flatnonzero(active >= min_active_days)
    if eligible.size > max_series:
        rng = np.random.default_rng(seed)
        eligible = np.sort(rng.choice(eligible, size=max_series, replace=False))
    return eligible
