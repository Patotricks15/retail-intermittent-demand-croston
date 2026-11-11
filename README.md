# Retail Intermittent Demand: Croston, SBA and TSB

Daily SKU-level demand forecasting for intermittent retail sales, benchmarked
with a rolling-origin backtest against simple baselines.

## Dataset

- **Online Retail II** (UCI, mirrored on Kaggle as
  [`mashlyn/online-retail-ii-uci`](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)).
- License as listed on the Kaggle page: CC0 (public domain). Check the Kaggle
  page before redistributing.
- 1,067,371 transaction lines, 2009-12-01 to 2011-12-09, UK online retailer.

The CSV is not committed. Download it with the Kaggle API, passing the token
inline so it is never written to disk:

```bash
KAGGLE_API_TOKEN=<your-token> kaggle datasets download -d mashlyn/online-retail-ii-uci -p data --unzip
```

## Cleaning and panel construction

Implemented in [`retail.py`](src/forecaster/data/retail.py).

- Invoices starting with `C` (cancellations) are dropped.
- Lines with `Quantity <= 0` or `Price <= 0` are dropped (returns, adjustments, free items).
- Only product StockCodes are kept (five digits, optional letters). Non-product
  codes such as `POST`, `D`, `M` and `BANK CHARGES` are dropped.
- Quantities are summed per SKU and calendar day, with zeros for days without sales.
- The final calendar day is dropped because it is partial.
- Customer ID is not used. It is missing for about 23% of lines and is not needed for SKU-day demand.

There is no imputation. Missing days are real zero demand for the SKU.

## Series selection (no leakage)

A SKU is eligible only if it has at least `min_active_days` days with positive
demand **before the first test origin**. Eligibility is computed on pre-test
history only. Eligible SKUs are then sampled with a fixed seed (`--seed`,
default 0) up to `--max-series`.

## Backtest protocol

Rolling origin with `--folds` folds of `--horizon` days (default 5 folds, 28 days).
Each forecaster receives only the trailing `--window-days` (default 365) of
history before the fold's origin. Test actuals are never passed to a model.

Tests verify that a fold's forecasts do not change when actuals from that fold's
test period (and later) are altered, and that forecasters receive only the
bounded pre-origin window.

## Methods

Let `y_t` be daily demand, `z_t` the nonzero demand size, and `p_t` the interval
between demands. Croston with smoothing `alpha` (size) and `beta` (occurrence):

- Croston: `hat y = z_hat / p_hat`, where size and interval are exponentially smoothed over demand events.
- SBA (Syntetos-Boylan): `hat y = (1 - alpha/2) * Croston`, correcting Croston's upward bias.
- TSB (Teunter-Syntetos-Babai): smooth the demand probability `p_t` every period,
  `hat y = p_hat * z_hat`. This keeps the forecast decaying during long zero runs,
  which the Croston family does not do.

`alpha` and `beta` are chosen from small grids by in-sample one-step MSE on the
training window only.

Baselines: historical mean over the window, and 28-day moving average.

## Metrics

- **WAPE** (panel level, per fold): `sum |y - hat y| / sum y`. Summed over series, so high-volume SKUs weigh more.
- **Bias**: `(sum hat y - sum y) / sum y`.
- **RMSSE** (per series, averaged): `sqrt(mean (y - hat y)^2 / s)`, where `s` is the
  in-sample lag-1 naive MSE over the training window.

Series with zero actuals in a fold have undefined per-series WAPE and RMSSE
contributions are skipped where undefined. The panel WAPE still includes their
absolute errors in the numerator.

## Results

Real data, `--horizon 28 --folds 5 --window-days 365 --min-active-days 30 --seed 0`.
Command: `python scripts/run_backtest.py --csv data/online_retail_II.csv --max-series 1500`.
Eligible series: 1,500 of 4,877 SKUs.

| Model | WAPE mean | WAPE std (folds) | Bias mean | RMSSE mean |
|---|---|---|---|---|
| moving_average_28 | **1.180** | 0.113 | -0.094 | 0.613 |
| tsb | 1.216 | 0.107 | -0.000 | **0.613** |
| sba | 1.250 | 0.135 | -0.015 | 0.643 |
| historical_mean | 1.267 | 0.195 | -0.055 | 0.645 |
| croston | 1.271 | 0.134 | 0.029 | 0.647 |

Series by demand class (Syntetos-Boylan on pre-test history): 1,376 lumpy,
197 intermittent, 103 none, 24 erratic, 4 smooth.

WAPE is above 1 for every model. The window is 28 days, most SKUs sell rarely,
and the forecast is a rate, so absolute error often exceeds the small
actual total. A WAPE above 1 is expected in this regime.

Reading: no method is clearly best. The intermittent-specific models
(TSB, SBA) are about on par with a 28-day moving average and beat the
historical mean on RMSSE. They do not win on WAPE. The fold-to-fold standard
deviation is comparable to the gaps between models, so the ranking is not
statistically separated. Repeat the run with other seeds before drawing a
conclusion. Results are written per series and fold to `outputs/backtest.csv`
(git-ignored).

## Repository layout

```
conf/features.yaml                 declared descriptor registry
src/forecaster/data/retail.py      loading, cleaning, SKU-day panel, series selection
src/forecaster/features/           ADI, CV^2, zero-run and recency descriptors, demand class
src/forecaster/models/             Croston, SBA, TSB, baselines
src/forecaster/evaluation/         rolling-origin folds, metrics, panel runner
scripts/run_backtest.py            CLI
scripts/check_neural_deps.py       fails if a neural forecasting dependency appears
tests/                             unit, leakage and parity tests
```

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/python scripts/check_neural_deps.py
```

## Scope

This repository covers the forecasting method, backtest, tests, CI and this
README. Terraform, Floci, architecture diagrams and LaTeX are out of scope
and are not included.
