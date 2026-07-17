"""XGBoost: global single-step-ahead model, quantile regression (P10/P50/P90),
rolled forward recursively for both the 30-day backtest and the true future forecast."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import xgboost as xgb

import config as cfg
from src.models import common

MODEL_NAME = "xgboost"


def make_predict_fn(models: dict, feature_cols: list, cat_cols: list):
    def predict_fn(X: pd.DataFrame) -> dict:
        X = X[feature_cols].copy()
        for c in cat_cols:
            X[c] = X[c].astype("category")
        return {f"p{int(q*100)}": models[q].predict(X) for q in cfg.QUANTILES}
    return predict_fn


def train_quantile_models(train_df, feature_cols, cat_cols):
    X_train = train_df[feature_cols].copy()
    for c in cat_cols:
        X_train[c] = X_train[c].astype("category")
    y_train = train_df[common.TARGET_COL].values

    models = {}
    for q in cfg.QUANTILES:
        model = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            enable_categorical=True,
            n_jobs=-1,
            random_state=cfg.SEED,
        )
        model.fit(X_train, y_train)
        models[q] = model
    return models


def main():
    t0 = time.time()
    print("Loading features...")
    df = pd.read_parquet(cfg.PROCESSED_DIR / "features.parquet")
    future_df = pd.read_parquet(cfg.PROCESSED_DIR / "future_covariates.parquet")

    train_df, test_df = common.train_test_split(df)
    feature_cols = common.get_feature_cols(df)
    cat_cols = common.STATIC_CAT_COLS

    print(f"Training {len(cfg.QUANTILES)} XGBoost quantile models on {len(train_df):,} rows...")
    models = train_quantile_models(train_df, feature_cols, cat_cols)
    predict_fn = make_predict_fn(models, feature_cols, cat_cols)

    print("Rolling forward over the 30-day backtest window...")
    backtest_result = common.recursive_forecast(predict_fn, train_df, test_df, feature_cols)
    backtest_result = backtest_result.rename(columns={"units_sold": "actual"})
    backtest_out = backtest_result[["date", "pharmacy_id", "med_id", "actual", "p10", "p50", "p90"]].copy()
    backtest_out["model"] = MODEL_NAME
    common.save_forecast(MODEL_NAME, backtest_out, "backtest")

    m = common.point_metrics(backtest_out["actual"], backtest_out["p50"])
    print(f"  backtest MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} MAPE={m['MAPE']:.3f} WAPE={m['WAPE']:.3f}")

    print("Rolling forward over the true future 30-day window...")
    future_result = common.recursive_forecast(predict_fn, df, future_df, feature_cols)
    future_out = future_result[["date", "pharmacy_id", "med_id", "p10", "p50", "p90"]].copy()
    future_out["model"] = MODEL_NAME
    common.save_forecast(MODEL_NAME, future_out, "future")

    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
