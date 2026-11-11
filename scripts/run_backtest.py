from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecaster.data.retail import daily_demand_panel, clean_sales, load_transactions, select_series
from forecaster.evaluation.metrics import wape
from forecaster.evaluation.run import evaluate_panel, summarize_folds
from forecaster.models.baselines import historical_mean, moving_average
from forecaster.models.intermittent import croston, sba, tsb


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="path to online_retail_II.csv")
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--window-days", type=int, default=365)
    parser.add_argument("--min-active-days", type=int, default=30)
    parser.add_argument("--max-series", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/backtest.csv"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    panel = daily_demand_panel(clean_sales(load_transactions(args.csv)))
    values = panel.to_numpy()
    cutoff = values.shape[1] - args.folds * args.horizon
    chosen = select_series(
        values,
        min_active_days=args.min_active_days,
        max_series=args.max_series,
        seed=args.seed,
        cutoff=cutoff,
    )
    sub = values[chosen]
    ids = [str(panel.index[i]) for i in chosen]

    forecasters = {
        "historical_mean": historical_mean,
        "moving_average_28": moving_average,
        "croston": croston,
        "sba": sba,
        "tsb": tsb,
    }
    rows = evaluate_panel(sub, ids, forecasters, args.horizon, args.folds, window=args.window_days)
    per_fold = summarize_folds(rows)

    summary = per_fold.groupby("model").agg(
        wape_mean=("wape_panel", "mean"),
        wape_std=("wape_panel", "std"),
        bias_mean=("bias_panel", "mean"),
        rmsse_mean=("rmsse_mean", "mean"),
    )
    print(f"series evaluated: {len(ids)} (of {values.shape[0]} SKUs)")
    print(summary.round(3).to_string())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    print(f"Per-series rows written to {args.out}")


if __name__ == "__main__":
    main()
