# Pharmacy Demand Forecasting and Inventory Risk Platform

Predicts 30-day medication demand for every pharmacy, benchmarks 5 forecasting
models against each other, and surfaces the results (forecasts, confidence
intervals, stockout alerts) in a Streamlit dashboard.

## What's real vs. synthetic

The requested data sources (Kaggle M5, Kaggle Pharmacy Sales, CDC FluView,
a weather API) all require accounts/API keys/downloads that weren't available
in this environment. Rather than skip them, this project **simulates
realistic data with the same structure and seasonal dynamics** those sources
would provide:

| Feature | Source in this project |
|---|---|
| Prescription/sales history | Simulated: 15 pharmacies × 30 medications × ~2.5 years of daily sales, mimicking M5/Kaggle's long-format store-item structure, with weekly/annual seasonality, a slow growth trend, and negative-binomial (overdispersed) count noise. |
| Seasonal illness (flu) | Simulated: a per-region "flu index" shaped like CDC FluView's weighted-ILI% curve (winter peaks, occasional bad seasons), used to drive extra demand for flu/cold and antibiotic medications. |
| Weather | Simulated: per-region daily temperature and precipitation with realistic seasonal curves (colder/more variable in the Northeast & Midwest, milder in the South), driving cold/allergy medication demand. |
| Holidays | **Real** — the `holidays` Python package's actual US calendar. Pharmacies "close" (zero sales) on major holidays and get a pre-holiday stock-up bump on chronic/OTC meds. |
| Nearby clinics | Simulated: a static clinic-density figure per pharmacy that scales baseline demand. |
| Day of week | Real calendar arithmetic on the simulated date range. |
| Insurance trends | Simulated: a slow per-region random-walk coverage index that gradually shifts baseline demand. |

Regenerate everything anytime with `scripts/run_pipeline.sh` — nothing here
depends on network access or credentials.

## Forecast design

The pipeline separates two windows:

- **Backtest window** (last 30 days of *actual* history): used to score every
  model against known ground truth (MAE/RMSE/MAPE/WAPE/pinball loss).
- **Future window** (today → today+29): the actual deliverable — a genuine
  30-day-ahead forecast with no ground truth, produced by rolling each
  trained model forward using "known future" covariates (weather/flu/holiday/
  insurance projections), the same assumption real deployments make about
  short-term weather/calendar forecasts being available in advance.

## Models

| Model | Approach | Confidence intervals |
|---|---|---|
| XGBoost | Global single-step model, recursively rolled forward 30 days | Native quantile regression (P10/P50/P90) |
| LightGBM | Same recursive rollout | Native quantile regression (P10/P50/P90) |
| Prophet | One model per (pharmacy, medication) series (450 total, fit in parallel), with flu/weather/insurance/holiday regressors | Native Prophet uncertainty intervals |
| LSTM | Global PyTorch encoder-decoder (seq2seq) with pharmacy/medication embeddings; decoder driven by known future covariates | In-sample residual std per horizon step |
| TFT | `pytorch-forecasting`'s Temporal Fusion Transformer, one global attention-based model, trained on the most recent ~240 days before the backtest window to keep CPU training to a few minutes | Native `QuantileLoss` (P10/P50/P90) |

All 5 models land in the same WAPE ballpark (~0.42–0.44) on the backtest, and
80% confidence interval coverage sits close to the nominal 80% for every
model — see `reports/model_comparison.csv` or the dashboard's "Model
Leaderboard" tab for exact numbers.

## Repo layout

```
config.py                      # shared constants: horizon, dates, paths, seed
src/
  data_gen/generate_synthetic_data.py   # pharmacies, meds, flu index, weather, sales, inventory
  features/build_features.py            # lags, rolling stats, calendar/holiday/flu/weather joins
  models/
    common.py                  # shared feature-column logic, metrics, recursive rollout
    xgboost_model.py
    lightgbm_model.py
    prophet_model.py
    lstm_model.py
    tft_model.py
  evaluate.py                  # combines all models' forecasts, builds the leaderboard
dashboard/app.py                # Streamlit app (reads precomputed outputs only)
scripts/run_pipeline.sh         # runs the full pipeline end to end
data/                            # gitignored; generated locally by the pipeline
models/                          # gitignored; trained model artifacts
reports/                         # model_comparison.csv, best_model_per_series.csv (checked in)
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Requires Python 3.11. Tested on macOS (Apple Silicon), CPU only — no GPU
required for any of the 5 models.

## Running the pipeline

```bash
./scripts/run_pipeline.sh
```

This regenerates the synthetic dataset, builds features, trains all 5
models, and writes the leaderboard + dashboard artifacts. Takes roughly
10-12 minutes end to end on a modern CPU (Prophet's 450 per-series fits run
in parallel and finish in ~15s; TFT is the slowest step at ~6-7 minutes).

Each step can also be run individually, e.g.:

```bash
.venv/bin/python src/data_gen/generate_synthetic_data.py
.venv/bin/python src/features/build_features.py
.venv/bin/python src/models/xgboost_model.py
.venv/bin/python src/evaluate.py
```

## Dashboard

```bash
.venv/bin/streamlit run dashboard/app.py
```

The dashboard reads only precomputed pipeline outputs (no live training) and
has four tabs:

- **Overview** — pharmacy network map colored by active stockout alerts, and
  aggregate demand trend with a 30-day forecast overlay.
- **Demand Forecast** — pick a pharmacy, medication, and model (or "best per
  series", auto-selected from backtest WAPE); shows recent actuals, the
  backtest prediction overlay, and the 30-day forecast with a shaded P10-P90
  confidence band.
- **Stockout Alerts** — flags pharmacy/medication combos where forecasted
  cumulative demand is projected to exceed current on-hand stock within 30
  days (assuming no reorder), ranked by severity.
- **Model Leaderboard** — WAPE and confidence-interval coverage by model,
  plus which model wins on the most individual series.

## Notes

- Dataset size (~15 pharmacies × 30 medications × 900 days ≈ 405k rows) was
  chosen so every model — including the two deep-learning ones — trains in
  minutes on a CPU. All 5 models are real, trained implementations, not
  stubs; see the "Models" table above for how each is scoped for speed.
- Every lag/rolling feature is built from data strictly before the day being
  predicted (leakage check enforced in `build_features.py`), and the
  recursive multi-step rollout for the tree-based models recomputes those
  features day-by-day from its own prior predictions rather than reading
  future-leaked values out of the feature table.
