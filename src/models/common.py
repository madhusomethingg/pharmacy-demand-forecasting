"""Shared helpers for all forecasting models: feature columns, metrics, and the
recursive multi-step rollout used by the tree-based models (XGBoost/LightGBM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import config as cfg

ID_COLS = ["pharmacy_id", "med_id", "date"]
TARGET_COL = "units_sold"
DROP_COLS = ["date", "units_sold", "on_hand", "is_backtest"]

STATIC_CAT_COLS = ["pharmacy_id", "med_id", "region", "store_type", "category"]

LAG_COLS = [f"lag_{l}" for l in cfg.LAG_DAYS]
ROLL_COLS = [f"roll_mean_{w}" for w in cfg.ROLLING_WINDOWS] + [f"roll_std_{w}" for w in cfg.ROLLING_WINDOWS]


def get_feature_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in DROP_COLS]


def train_test_split(df: pd.DataFrame):
    train = df[df["is_backtest"] == 0].reset_index(drop=True)
    test = df[df["is_backtest"] == 1].reset_index(drop=True)
    return train, test


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def wape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else float("nan")


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = y_true > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))


def pinball_loss(y_true, y_pred, q: float) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def point_metrics(y_true, y_pred) -> dict:
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "MAPE": mape(y_true, y_pred), "WAPE": wape(y_true, y_pred)}


# ---------------------------------------------------------------------------
# Recursive multi-step rollout (for XGBoost / LightGBM, which are trained as
# single-step-ahead models and rolled forward day by day).
# ---------------------------------------------------------------------------

def seed_history(actuals_df: pd.DataFrame, max_lag: int) -> dict:
    """Builds {(pharmacy_id, med_id): [oldest..newest units_sold]} seeded from actuals."""
    hist = {}
    for keys, g in actuals_df.sort_values("date").groupby(["pharmacy_id", "med_id"], observed=True):
        hist[keys] = list(g[TARGET_COL].to_numpy()[-max_lag:])
    return hist


def recursive_forecast(predict_fn, seed_df: pd.DataFrame, covariates_df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Rolls a single-step model forward over every date in covariates_df.

    predict_fn(X: DataFrame) -> dict{quantile_label: np.ndarray}, e.g. {"p50": [...]}
    seed_df: actual history (pharmacy_id, med_id, date, units_sold) used to seed lag buffers.
    covariates_df: one row per (pharmacy_id, med_id, date) to forecast, with every
        feature column already populated EXCEPT lag_*/roll_* (those get recomputed here).
    """
    max_lag = max(cfg.LAG_DAYS + cfg.ROLLING_WINDOWS)
    hist = seed_history(seed_df, max_lag)

    covariates_df = covariates_df.sort_values("date").reset_index(drop=True)
    horizon_dates = sorted(covariates_df["date"].unique())

    result_chunks = []
    for date in horizon_dates:
        day_df = covariates_df[covariates_df["date"] == date].copy().reset_index(drop=True)

        lag_vals = {l: np.empty(len(day_df)) for l in cfg.LAG_DAYS}
        roll_mean_vals = {w: np.empty(len(day_df)) for w in cfg.ROLLING_WINDOWS}
        roll_std_vals = {w: np.empty(len(day_df)) for w in cfg.ROLLING_WINDOWS}

        for i, (ph, med) in enumerate(zip(day_df["pharmacy_id"], day_df["med_id"])):
            h = hist[(ph, med)]
            for l in cfg.LAG_DAYS:
                lag_vals[l][i] = h[-l] if len(h) >= l else np.mean(h)
            for w in cfg.ROLLING_WINDOWS:
                window = h[-w:]
                roll_mean_vals[w][i] = np.mean(window)
                roll_std_vals[w][i] = np.std(window) if len(window) > 1 else 0.0

        for l in cfg.LAG_DAYS:
            day_df[f"lag_{l}"] = lag_vals[l]
        for w in cfg.ROLLING_WINDOWS:
            day_df[f"roll_mean_{w}"] = roll_mean_vals[w]
            day_df[f"roll_std_{w}"] = roll_std_vals[w]

        preds = predict_fn(day_df[feature_cols])
        for label, arr in preds.items():
            day_df[label] = arr

        driver = preds.get("p50", next(iter(preds.values())))
        for i, (ph, med) in enumerate(zip(day_df["pharmacy_id"], day_df["med_id"])):
            hist[(ph, med)].append(max(float(driver[i]), 0.0))
            hist[(ph, med)] = hist[(ph, med)][-max_lag:]

        result_chunks.append(day_df)

    return pd.concat(result_chunks, ignore_index=True)


def save_forecast(model_name: str, df: pd.DataFrame, kind: str):
    """kind: 'backtest' (has an 'actual' column) or 'future' (no ground truth)."""
    out_dir = cfg.PROCESSED_DIR / "forecasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"{model_name}_{kind}.parquet", index=False)
