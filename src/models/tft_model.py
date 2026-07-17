"""Temporal Fusion Transformer (pytorch-forecasting): one global attention-based
model over all 450 series, with native multi-horizon quantile output (P10/P50/P90).

Sized for CPU: training history is capped to the most recent ~240 days before the
backtest window (rather than the full ~870-day history) to keep one run to a few
minutes, per the "small/fast config" scoping agreed with the user.
"""
import os
import sys
import time
import datetime as dt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl

from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

import config as cfg
from src.models import common

MODEL_NAME = "tft"

TRAIN_HISTORY_DAYS = 240
ENCODER_LENGTH = 60
PRED_LENGTH = cfg.FORECAST_HORIZON

SMOKE = os.environ.get("TFT_SMOKE") == "1"

KEEP_COLS = [
    "date", "pharmacy_id", "med_id", "units_sold", "region", "store_type", "category",
    "nearby_clinics", "day_of_week", "month", "is_weekend", "is_holiday", "is_closed",
    "is_reduced_hours", "is_pre_holiday", "flu_index", "temp_f", "precip_mm", "insurance_index",
]


def prep_combined():
    df = pd.read_parquet(cfg.PROCESSED_DIR / "features.parquet")
    future_df = pd.read_parquet(cfg.PROCESSED_DIR / "future_covariates.parquet")

    hist = df[KEEP_COLS].copy()
    fut = future_df.copy()
    fut["units_sold"] = 0.0  # placeholder; TFT only feeds the target to the encoder, never the decoder
    fut = fut[KEEP_COLS]

    combined = pd.concat([hist, fut], ignore_index=True)

    if SMOKE:
        keep_pharmacies = sorted(combined["pharmacy_id"].unique())[:3]
        keep_meds = sorted(combined["med_id"].unique())[:5]
        combined = combined[combined["pharmacy_id"].isin(keep_pharmacies) & combined["med_id"].isin(keep_meds)]

    cutoff_date = pd.Timestamp(cfg.BACKTEST_START) - pd.Timedelta(days=TRAIN_HISTORY_DAYS)
    combined = combined[combined["date"] >= cutoff_date].copy()

    combined = combined.sort_values(["pharmacy_id", "med_id", "date"]).reset_index(drop=True)
    combined["time_idx"] = (
        combined.groupby(["pharmacy_id", "med_id"], observed=True)["date"].rank(method="dense").astype(int) - 1
    )

    # Cyclical (not categorical) calendar encodings: the truncated training window can miss
    # some month/day-of-week values entirely, which breaks a categorical encoder on unseen labels.
    combined["dow_sin"] = np.sin(2 * np.pi * combined["day_of_week"] / 7)
    combined["dow_cos"] = np.cos(2 * np.pi * combined["day_of_week"] / 7)
    combined["month_sin"] = np.sin(2 * np.pi * combined["month"] / 12)
    combined["month_cos"] = np.cos(2 * np.pi * combined["month"] / 12)

    for c in ["pharmacy_id", "med_id", "region", "store_type", "category"]:
        combined[c] = combined[c].astype(str).astype("category")
    for c in ["is_weekend", "is_holiday", "is_closed", "is_reduced_hours", "is_pre_holiday",
              "flu_index", "temp_f", "precip_mm", "insurance_index", "nearby_clinics", "units_sold",
              "dow_sin", "dow_cos", "month_sin", "month_cos"]:
        combined[c] = combined[c].astype(float)

    return combined


def main():
    t0 = time.time()
    print(f"Preparing combined TFT dataframe (smoke test: {SMOKE})...")
    combined = prep_combined()

    training_cutoff_date = pd.Timestamp(cfg.BACKTEST_START) - pd.Timedelta(days=1)
    training_cutoff_idx = int(combined.loc[combined["date"] == training_cutoff_date, "time_idx"].iloc[0])
    backtest_end_idx = training_cutoff_idx + PRED_LENGTH
    future_end_idx = backtest_end_idx + PRED_LENGTH
    print(f"  rows={len(combined):,}  training_cutoff_idx={training_cutoff_idx}")

    training = TimeSeriesDataSet(
        combined[combined["time_idx"] <= training_cutoff_idx],
        time_idx="time_idx",
        target="units_sold",
        group_ids=["pharmacy_id", "med_id"],
        min_encoder_length=ENCODER_LENGTH,
        max_encoder_length=ENCODER_LENGTH,
        min_prediction_length=PRED_LENGTH,
        max_prediction_length=PRED_LENGTH,
        static_categoricals=["pharmacy_id", "med_id", "region", "store_type", "category"],
        static_reals=["nearby_clinics"],
        time_varying_known_categoricals=[],
        time_varying_known_reals=[
            "is_weekend", "is_holiday", "is_closed", "is_reduced_hours", "is_pre_holiday",
            "flu_index", "temp_f", "precip_mm", "insurance_index",
            "dow_sin", "dow_cos", "month_sin", "month_cos",
        ],
        time_varying_unknown_reals=["units_sold"],
        target_normalizer=GroupNormalizer(groups=["pharmacy_id", "med_id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=False,
    )

    backtest_ds = TimeSeriesDataSet.from_dataset(
        training, combined[combined["time_idx"] <= backtest_end_idx], predict=True, stop_randomization=True
    )
    future_ds = TimeSeriesDataSet.from_dataset(
        training, combined[combined["time_idx"] <= future_end_idx], predict=True, stop_randomization=True
    )

    batch_size = 32 if SMOKE else 128
    train_dl = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    backtest_dl = backtest_ds.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    future_dl = future_ds.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.03,
        hidden_size=16,
        attention_head_size=1,
        dropout=0.15,
        hidden_continuous_size=8,
        loss=QuantileLoss(quantiles=cfg.QUANTILES),
        optimizer="adam",
    )
    print(f"  TFT params: {sum(p.numel() for p in tft.parameters()):,}")

    n_epochs = 1 if SMOKE else 4
    trainer = pl.Trainer(
        max_epochs=n_epochs,
        accelerator="cpu",
        enable_progress_bar=True,
        logger=False,
        enable_checkpointing=False,
        gradient_clip_val=0.1,
    )
    print(f"Training TFT for {n_epochs} epoch(s)...")
    trainer.fit(tft, train_dataloaders=train_dl)
    print(f"  training done ({time.time()-t0:.0f}s elapsed)")

    def predict_and_format(dataloader, ds):
        raw = tft.predict(dataloader, mode="quantiles", return_index=True)
        quantile_preds = raw.output.numpy()  # (n_series, pred_len, n_quantiles)
        index_df = raw.index  # one row per series: group ids + first decoder time_idx
        idx_to_date = combined.drop_duplicates(["pharmacy_id", "med_id", "time_idx"]).set_index(
            ["pharmacy_id", "med_id", "time_idx"]
        )["date"]
        rows = []
        for i, row in index_df.iterrows():
            ph, med, start_idx = row["pharmacy_id"], row["med_id"], int(row["time_idx"])
            for h in range(PRED_LENGTH):
                t_idx = start_idx + h
                date = idx_to_date.get((ph, med, t_idx))
                rows.append({
                    "date": date, "pharmacy_id": ph, "med_id": med,
                    "p10": max(float(quantile_preds[i, h, 0]), 0.0),
                    "p50": max(float(quantile_preds[i, h, 1]), 0.0),
                    "p90": max(float(quantile_preds[i, h, 2]), 0.0),
                })
        return pd.DataFrame(rows)

    print("Predicting backtest window...")
    backtest_result = predict_and_format(backtest_dl, backtest_ds)
    is_closed_lookup = combined.set_index(["pharmacy_id", "med_id", "date"])["is_closed"]
    backtest_result["is_closed"] = backtest_result.apply(
        lambda r: is_closed_lookup.get((r["pharmacy_id"], r["med_id"], r["date"]), 0.0), axis=1
    )
    backtest_result.loc[backtest_result["is_closed"] == 1, ["p10", "p50", "p90"]] = 0.0

    actuals = combined[(combined["date"] >= pd.Timestamp(cfg.BACKTEST_START)) & (combined["date"] <= pd.Timestamp(cfg.HIST_END))]
    actuals = actuals[["date", "pharmacy_id", "med_id", "units_sold"]].rename(columns={"units_sold": "actual"})
    backtest_out = backtest_result.merge(actuals, on=["date", "pharmacy_id", "med_id"], how="left")
    backtest_out = backtest_out[["date", "pharmacy_id", "med_id", "actual", "p10", "p50", "p90"]]
    backtest_out["model"] = MODEL_NAME
    common.save_forecast(MODEL_NAME, backtest_out, "backtest" if not SMOKE else "backtest_smoke")

    m = common.point_metrics(backtest_out["actual"], backtest_out["p50"])
    print(f"  backtest MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} MAPE={m['MAPE']:.3f} WAPE={m['WAPE']:.3f}")

    print("Predicting future window...")
    future_result = predict_and_format(future_dl, future_ds)
    future_out = future_result[["date", "pharmacy_id", "med_id", "p10", "p50", "p90"]].copy()
    future_out["model"] = MODEL_NAME
    common.save_forecast(MODEL_NAME, future_out, "future" if not SMOKE else "future_smoke")

    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
