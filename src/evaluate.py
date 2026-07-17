"""Combines every model's backtest + future forecasts into unified artifacts for
the dashboard, and builds the model leaderboard (reports/model_comparison.csv)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config as cfg
from src.models import common

MODELS = ["xgboost", "lightgbm", "prophet", "lstm", "tft"]
FORECASTS_DIR = cfg.PROCESSED_DIR / "forecasts"


def main():
    print("Loading per-model forecasts...")
    backtest_frames, future_frames = [], []
    for model in MODELS:
        bt_path = FORECASTS_DIR / f"{model}_backtest.parquet"
        fu_path = FORECASTS_DIR / f"{model}_future.parquet"
        if bt_path.exists():
            backtest_frames.append(pd.read_parquet(bt_path))
        if fu_path.exists():
            future_frames.append(pd.read_parquet(fu_path))

    backtest = pd.concat(backtest_frames, ignore_index=True)
    future = pd.concat(future_frames, ignore_index=True)

    print("Computing leaderboard metrics on the 30-day backtest window...")
    rows = []
    for model, g in backtest.groupby("model"):
        pm = common.point_metrics(g["actual"], g["p50"])
        pin10 = common.pinball_loss(g["actual"], g["p10"], 0.1)
        pin50 = common.pinball_loss(g["actual"], g["p50"], 0.5)
        pin90 = common.pinball_loss(g["actual"], g["p90"], 0.9)
        coverage_80 = float(((g["actual"] >= g["p10"]) & (g["actual"] <= g["p90"])).mean())
        rows.append({
            "model": model, "MAE": pm["MAE"], "RMSE": pm["RMSE"], "MAPE": pm["MAPE"], "WAPE": pm["WAPE"],
            "pinball_p10": pin10, "pinball_p50": pin50, "pinball_p90": pin90,
            "coverage_80pct_interval": coverage_80,
        })
    leaderboard = pd.DataFrame(rows).sort_values("WAPE").reset_index(drop=True)
    leaderboard.to_csv(cfg.REPORTS_DIR / "model_comparison.csv", index=False)
    print(leaderboard.to_string(index=False))

    print("\nComputing best model per (pharmacy, medication) series by WAPE...")
    per_series_rows = []
    for (model, ph, med), g in backtest.groupby(["model", "pharmacy_id", "med_id"]):
        per_series_rows.append({
            "model": model, "pharmacy_id": ph, "med_id": med,
            "WAPE": common.wape(g["actual"], g["p50"]),
        })
    per_series = pd.DataFrame(per_series_rows)
    best_per_series = per_series.loc[per_series.groupby(["pharmacy_id", "med_id"])["WAPE"].idxmin()]
    best_per_series = best_per_series.rename(columns={"model": "best_model", "WAPE": "best_model_wape"})
    best_per_series.to_csv(cfg.REPORTS_DIR / "best_model_per_series.csv", index=False)
    print(f"  wrote best_model_per_series.csv ({len(best_per_series)} series)")
    print("  best-model win counts:\n", best_per_series["best_model"].value_counts().to_string())

    print("\nWriting unified forecast artifact for the dashboard...")
    backtest["kind"] = "backtest"
    future["kind"] = "future"
    future["actual"] = pd.NA
    unified = pd.concat([backtest, future], ignore_index=True)
    unified.to_parquet(cfg.PROCESSED_DIR / "forecasts.parquet", index=False)
    print(f"  wrote forecasts.parquet ({len(unified):,} rows)")

    print("\nDone.")


if __name__ == "__main__":
    main()
