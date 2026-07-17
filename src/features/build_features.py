"""Builds the model-ready feature table from the raw synthetic data.

Leakage rule: every lag/rolling feature for day t is computed from data
strictly before t (rolling stats are built on a series already shifted by 1).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import config as cfg


def load_raw():
    sales = pd.read_parquet(cfg.RAW_DIR / "sales.parquet")
    pharmacies = pd.read_csv(cfg.RAW_DIR / "pharmacies.csv")
    medications = pd.read_csv(cfg.RAW_DIR / "medications.csv")
    flu_index = pd.read_csv(cfg.RAW_DIR / "flu_index.csv", parse_dates=["date"])
    weather = pd.read_csv(cfg.RAW_DIR / "weather.csv", parse_dates=["date"])
    insurance_trend = pd.read_csv(cfg.RAW_DIR / "insurance_trend.csv", parse_dates=["month"])
    holidays_df = pd.read_csv(cfg.RAW_DIR / "holidays.csv", parse_dates=["date"])
    sales["date"] = pd.to_datetime(sales["date"])
    return sales, pharmacies, medications, flu_index, weather, insurance_trend, holidays_df


def build_calendar(dates, holidays_df):
    holiday_set = set(holidays_df["date"])
    closed_set = set(holidays_df.loc[holidays_df["pharmacy_closed"], "date"])
    pre_holiday_set = set(d - pd.Timedelta(days=1) for d in holidays_df["date"])

    cal = pd.DataFrame({"date": dates})
    cal["day_of_week"] = cal["date"].dt.dayofweek
    cal["is_weekend"] = cal["day_of_week"].isin([5, 6]).astype(int)
    cal["month"] = cal["date"].dt.month
    cal["day_of_year"] = cal["date"].dt.dayofyear
    cal["is_holiday"] = cal["date"].isin(holiday_set).astype(int)
    cal["is_closed"] = cal["date"].isin(closed_set).astype(int)
    cal["is_reduced_hours"] = (cal["is_holiday"] & ~cal["date"].isin(closed_set)).astype(int)
    cal["is_pre_holiday"] = cal["date"].isin(pre_holiday_set).astype(int)
    cal["time_idx"] = (cal["date"] - cal["date"].min()).dt.days
    return cal


def attach_exogenous(base: pd.DataFrame, pharmacies, medications, cal, flu_index, weather, insurance_trend) -> pd.DataFrame:
    """Joins static + regional/calendar covariates onto a (pharmacy_id, med_id, date) frame."""
    df = base.merge(pharmacies[["pharmacy_id", "region", "store_type", "nearby_clinics"]], on="pharmacy_id", how="left")
    df = df.merge(medications[["med_id", "category"]], on="med_id", how="left")
    df = df.merge(cal, on="date", how="left")
    df = df.merge(flu_index[["date", "region", "flu_index"]], on=["date", "region"], how="left")
    df = df.merge(weather[["date", "region", "temp_f", "precip_mm"]], on=["date", "region"], how="left")

    ins = insurance_trend.copy()
    ins["month"] = ins["month"].dt.to_period("M")
    df["_month"] = df["date"].dt.to_period("M")
    df = df.merge(
        ins.rename(columns={"month": "_month"})[["_month", "region", "insurance_index"]],
        on=["_month", "region"],
        how="left",
    )
    df = df.drop(columns=["_month"])
    return df


def main():
    print("Loading raw data...")
    sales, pharmacies, medications, flu_index, weather, insurance_trend, holidays_df = load_raw()

    print("Building calendar features (spans history + future forecast window)...")
    full_dates = pd.Series(pd.date_range(cfg.HIST_START, cfg.FUTURE_END, freq="D"))
    cal = build_calendar(full_dates, holidays_df)

    print("Merging dimension + regional signal tables (historical rows)...")
    df = attach_exogenous(sales, pharmacies, medications, cal, flu_index, weather, insurance_trend)

    print("Building lag + rolling features (no leakage: based on shift(1))...")
    df = df.sort_values(["pharmacy_id", "med_id", "date"]).reset_index(drop=True)
    grp_cols = ["pharmacy_id", "med_id"]

    for lag in cfg.LAG_DAYS:
        df[f"lag_{lag}"] = df.groupby(grp_cols)["units_sold"].shift(lag)

    shifted = df.groupby(grp_cols)["units_sold"].shift(1)
    df["_shifted"] = shifted
    for w in cfg.ROLLING_WINDOWS:
        df[f"roll_mean_{w}"] = df.groupby(grp_cols)["_shifted"].transform(
            lambda x: x.rolling(w, min_periods=1).mean()
        )
        df[f"roll_std_{w}"] = df.groupby(grp_cols)["_shifted"].transform(
            lambda x: x.rolling(w, min_periods=1).std()
        ).fillna(0.0)
    df = df.drop(columns=["_shifted"])

    cat_cols = ["pharmacy_id", "med_id", "region", "store_type", "category"]
    for c in cat_cols:
        df[c] = df[c].astype("category")

    df["is_backtest"] = (df["date"] >= pd.Timestamp(cfg.BACKTEST_START)).astype(int)

    n_before = len(df)
    df_model = df.dropna(subset=[f"lag_{max(cfg.LAG_DAYS)}"]).reset_index(drop=True)
    print(f"Dropped {n_before - len(df_model):,} warm-up rows lacking full lag history "
          f"(kept {len(df_model):,} of {n_before:,}).")

    out_path = cfg.PROCESSED_DIR / "features.parquet"
    df_model.to_parquet(out_path, index=False)

    print("\nSanity checks:")
    print(f"  feature columns: {list(df_model.columns)}")
    print(f"  any NaNs left: {df_model.isna().sum()[df_model.isna().sum() > 0]}")
    print(f"  train rows: {(df_model['is_backtest'] == 0).sum():,}  backtest rows: {(df_model['is_backtest'] == 1).sum():,}")
    print(f"  backtest date range: {df_model.loc[df_model['is_backtest']==1,'date'].min()} .. {df_model.loc[df_model['is_backtest']==1,'date'].max()}")
    print("\nWrote", out_path)

    print("\nBuilding future covariate frame (no ground truth, used for the real 30-day forecast)...")
    future_dates = pd.date_range(cfg.FUTURE_START, cfg.FUTURE_END, freq="D")
    series_keys = sales[["pharmacy_id", "med_id"]].drop_duplicates()
    future_base = series_keys.merge(pd.DataFrame({"date": future_dates}), how="cross")
    future_df = attach_exogenous(future_base, pharmacies, medications, cal, flu_index, weather, insurance_trend)
    for c in cat_cols:
        future_df[c] = future_df[c].astype("category")
    future_out_path = cfg.PROCESSED_DIR / "future_covariates.parquet"
    future_df.to_parquet(future_out_path, index=False)
    print(f"  future covariate rows: {len(future_df):,}  date range: {future_df['date'].min()} .. {future_df['date'].max()}")
    print("  any NaNs:", future_df.isna().sum()[future_df.isna().sum() > 0].to_dict())
    print("Wrote", future_out_path)


if __name__ == "__main__":
    main()
