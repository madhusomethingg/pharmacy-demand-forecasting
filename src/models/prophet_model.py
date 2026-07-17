"""Prophet: one model per (pharmacy, medication) series, with flu/weather/insurance/
holiday regressors and Prophet's native uncertainty intervals. Fit in parallel across
processes since each of the 450 series gets its own model."""
import sys
import time
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import config as cfg
from src.models import common

MODEL_NAME = "prophet"
REGRESSOR_COLS = ["flu_index", "temp_f", "precip_mm", "insurance_index", "is_pre_holiday", "is_reduced_hours"]


def fit_predict_one(args):
    pharmacy_id, med_id, train_pdf, predict_pdf = args
    logging.getLogger("prophet").setLevel(logging.WARNING)
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    from prophet import Prophet

    model = Prophet(interval_width=0.8, weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    for r in REGRESSOR_COLS:
        model.add_regressor(r)
    model.fit(train_pdf[["ds", "y"] + REGRESSOR_COLS])

    fcst = model.predict(predict_pdf[["ds"] + REGRESSOR_COLS])
    out = fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    out["pharmacy_id"] = pharmacy_id
    out["med_id"] = med_id
    out["is_closed"] = predict_pdf["is_closed"].values
    return out


def main():
    t0 = time.time()
    print("Loading features...")
    df = pd.read_parquet(cfg.PROCESSED_DIR / "features.parquet")
    future_df = pd.read_parquet(cfg.PROCESSED_DIR / "future_covariates.parquet")
    train_df, test_df = common.train_test_split(df)

    series_keys = df[["pharmacy_id", "med_id"]].drop_duplicates().values.tolist()
    print(f"Preparing {len(series_keys)} per-series Prophet jobs...")

    jobs = []
    for pharmacy_id, med_id in series_keys:
        tr = train_df[(train_df.pharmacy_id == pharmacy_id) & (train_df.med_id == med_id) & (train_df.is_closed == 0)]
        tr_pdf = tr.rename(columns={"date": "ds", "units_sold": "y"})[["ds", "y"] + REGRESSOR_COLS]

        te = test_df[(test_df.pharmacy_id == pharmacy_id) & (test_df.med_id == med_id)]
        fu = future_df[(future_df.pharmacy_id == pharmacy_id) & (future_df.med_id == med_id)]
        pred_pdf = pd.concat(
            [
                te.rename(columns={"date": "ds"})[["ds", "is_closed"] + REGRESSOR_COLS],
                fu.rename(columns={"date": "ds"})[["ds", "is_closed"] + REGRESSOR_COLS],
            ],
            ignore_index=True,
        ).sort_values("ds")
        jobs.append((pharmacy_id, med_id, tr_pdf, pred_pdf))

    print(f"Fitting {len(jobs)} Prophet models in parallel (this takes a few minutes)...")
    results = []
    done = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(fit_predict_one, job) for job in jobs]
        for fut in as_completed(futures):
            results.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} series fit ({time.time()-t0:.0f}s elapsed)")

    combined = pd.concat(results, ignore_index=True)
    combined["ds"] = pd.to_datetime(combined["ds"])
    for c in ["yhat", "yhat_lower", "yhat_upper"]:
        combined[c] = combined[c].clip(lower=0)
    combined.loc[combined["is_closed"] == 1, ["yhat", "yhat_lower", "yhat_upper"]] = 0.0
    combined = combined.rename(columns={"ds": "date", "yhat_lower": "p10", "yhat": "p50", "yhat_upper": "p90"})

    backtest_result = combined[combined["date"] < pd.Timestamp(cfg.FUTURE_START)].copy()
    future_result = combined[combined["date"] >= pd.Timestamp(cfg.FUTURE_START)].copy()

    actuals = test_df[["date", "pharmacy_id", "med_id", "units_sold"]].rename(columns={"units_sold": "actual"})
    backtest_out = backtest_result.merge(actuals, on=["date", "pharmacy_id", "med_id"], how="left")
    backtest_out = backtest_out[["date", "pharmacy_id", "med_id", "actual", "p10", "p50", "p90"]]
    backtest_out["model"] = MODEL_NAME
    common.save_forecast(MODEL_NAME, backtest_out, "backtest")

    m = common.point_metrics(backtest_out["actual"], backtest_out["p50"])
    print(f"  backtest MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} MAPE={m['MAPE']:.3f} WAPE={m['WAPE']:.3f}")

    future_out = future_result[["date", "pharmacy_id", "med_id", "p10", "p50", "p90"]].copy()
    future_out["model"] = MODEL_NAME
    common.save_forecast(MODEL_NAME, future_out, "future")

    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
