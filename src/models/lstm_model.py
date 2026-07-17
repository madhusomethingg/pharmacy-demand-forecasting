"""LSTM: a global encoder-decoder (seq2seq) model over all 450 series.

Encoder reads a 60-day lookback window (past demand + covariates). Decoder is
driven by the 30 days of *known future* covariates (weather/flu/holiday/insurance)
-- the same "known future regressor" assumption Prophet and the tree models use.
Per-series pharmacy/medication embeddings let one global model differentiate series.
Confidence intervals come from the std of in-sample residuals, per horizon step.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import config as cfg
from src.models import common

MODEL_NAME = "lstm"

LOOKBACK = 60
HORIZON = cfg.FORECAST_HORIZON
STRIDE = 14
CONT_COLS = ["flu_index", "temp_f", "precip_mm", "insurance_index", "nearby_clinics",
             "dow_sin", "dow_cos", "is_holiday", "is_closed", "is_pre_holiday"]

torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)


def add_calendar_trig(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return df


class Seq2SeqLSTM(nn.Module):
    def __init__(self, n_pharmacies, n_meds, cont_dim, emb_ph=4, emb_med=6, hidden=64):
        super().__init__()
        self.ph_emb = nn.Embedding(n_pharmacies, emb_ph)
        self.med_emb = nn.Embedding(n_meds, emb_med)
        self.encoder = nn.LSTM(1 + cont_dim + emb_ph + emb_med, hidden, batch_first=True)
        self.decoder = nn.LSTM(cont_dim + emb_ph + emb_med, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, enc_y, enc_cont, dec_cont, ph_idx, med_idx):
        ph_e = self.ph_emb(ph_idx)
        med_e = self.med_emb(med_idx)
        L, H = enc_cont.shape[1], dec_cont.shape[1]
        enc_in = torch.cat([enc_y.unsqueeze(-1), enc_cont, ph_e.unsqueeze(1).repeat(1, L, 1), med_e.unsqueeze(1).repeat(1, L, 1)], dim=-1)
        _, (h, c) = self.encoder(enc_in)
        dec_in = torch.cat([dec_cont, ph_e.unsqueeze(1).repeat(1, H, 1), med_e.unsqueeze(1).repeat(1, H, 1)], dim=-1)
        dec_out, _ = self.decoder(dec_in, (h, c))
        return self.head(dec_out).squeeze(-1)


def build_series_frames(df, future_df):
    combined = pd.concat(
        [
            df[["date", "pharmacy_id", "med_id", "units_sold"] + ["day_of_week", "flu_index", "temp_f", "precip_mm", "insurance_index", "nearby_clinics", "is_holiday", "is_closed", "is_pre_holiday"]],
            future_df.assign(units_sold=np.nan)[["date", "pharmacy_id", "med_id", "units_sold"] + ["day_of_week", "flu_index", "temp_f", "precip_mm", "insurance_index", "is_holiday", "is_closed", "is_pre_holiday"] + (["nearby_clinics"] if "nearby_clinics" in future_df.columns else [])],
        ],
        ignore_index=True,
    )
    combined = add_calendar_trig(combined).sort_values(["pharmacy_id", "med_id", "date"]).reset_index(drop=True)
    return combined


def main():
    t0 = time.time()
    print("Loading features...")
    df = pd.read_parquet(cfg.PROCESSED_DIR / "features.parquet")
    future_df = pd.read_parquet(cfg.PROCESSED_DIR / "future_covariates.parquet")

    pharmacy_ids = sorted(df["pharmacy_id"].unique().tolist())
    med_ids = sorted(df["med_id"].unique().tolist())
    ph_to_idx = {p: i for i, p in enumerate(pharmacy_ids)}
    med_to_idx = {m: i for i, m in enumerate(med_ids)}

    print("Standardizing continuous covariates (stats from historical data only)...")
    train_only = df[df["is_backtest"] == 0]
    train_only = add_calendar_trig(train_only)
    cont_mean = train_only[CONT_COLS].mean()
    cont_std = train_only[CONT_COLS].std().replace(0, 1.0)

    print("Building continuous per-series frames (history + future covariates)...")
    combined = build_series_frames(df, future_df)
    combined["y_log"] = np.log1p(combined["units_sold"].clip(lower=0))
    combined[CONT_COLS] = (combined[CONT_COLS] - cont_mean) / cont_std

    series_data = {}
    for (ph, med), g in combined.groupby(["pharmacy_id", "med_id"], observed=True):
        g = g.sort_values("date")
        series_data[(ph, med)] = {
            "date": g["date"].to_numpy(),
            "y_log": g["y_log"].to_numpy(dtype=np.float32),
            "X": g[CONT_COLS].to_numpy(dtype=np.float32),
        }

    print("Building sliding-window training samples...")
    enc_y_list, enc_x_list, dec_x_list, dec_y_list, ph_idx_list, med_idx_list = [], [], [], [], [], []
    backtest_start_np = np.datetime64(cfg.BACKTEST_START)
    for (ph, med), data in series_data.items():
        n = len(data["y_log"])
        max_start = n - LOOKBACK - HORIZON
        for s in range(0, max_start + 1, STRIDE):
            window_end_date = data["date"][s + LOOKBACK + HORIZON - 1]
            if window_end_date >= backtest_start_np:
                continue  # keep training windows strictly before the backtest/future window
            enc_y_list.append(data["y_log"][s:s + LOOKBACK])
            enc_x_list.append(data["X"][s:s + LOOKBACK])
            dec_x_list.append(data["X"][s + LOOKBACK:s + LOOKBACK + HORIZON])
            dec_y_list.append(data["y_log"][s + LOOKBACK:s + LOOKBACK + HORIZON])
            ph_idx_list.append(ph_to_idx[ph])
            med_idx_list.append(med_to_idx[med])

    enc_y = torch.tensor(np.stack(enc_y_list))
    enc_x = torch.tensor(np.stack(enc_x_list))
    dec_x = torch.tensor(np.stack(dec_x_list))
    dec_y = torch.tensor(np.stack(dec_y_list))
    ph_idx = torch.tensor(ph_idx_list, dtype=torch.long)
    med_idx = torch.tensor(med_idx_list, dtype=torch.long)
    print(f"  {len(enc_y):,} training windows")

    dataset = TensorDataset(enc_y, enc_x, dec_x, dec_y, ph_idx, med_idx)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)

    model = Seq2SeqLSTM(len(pharmacy_ids), len(med_ids), cont_dim=len(CONT_COLS))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.MSELoss()

    n_epochs = 12
    print(f"Training LSTM for {n_epochs} epochs...")
    model.train()
    for epoch in range(n_epochs):
        total_loss, n_batches = 0.0, 0
        for b_enc_y, b_enc_x, b_dec_x, b_dec_y, b_ph, b_med in loader:
            opt.zero_grad()
            pred = model(b_enc_y, b_enc_x, b_dec_x, b_ph, b_med)
            loss = loss_fn(pred, b_dec_y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        print(f"  epoch {epoch+1}/{n_epochs}  MSE(log1p)={total_loss/n_batches:.4f}  ({time.time()-t0:.0f}s elapsed)")

    print("Estimating per-horizon-step residual std (in-sample, for confidence intervals)...")
    model.eval()
    with torch.no_grad():
        sample_idx = np.random.choice(len(enc_y), size=min(4000, len(enc_y)), replace=False)
        preds = model(enc_y[sample_idx], enc_x[sample_idx], dec_x[sample_idx], ph_idx[sample_idx], med_idx[sample_idx])
        resid = (dec_y[sample_idx] - preds).numpy()
    sigma_h = resid.std(axis=0) * 1.15  # small inflation: in-sample residuals underestimate true uncertainty
    z80 = 1.2816

    def infer_window(end_date_exclusive_start, keys):
        """Runs the trained model for one encoder/decoder window per series in `keys`,
        where the decoder covariates span the FORECAST_HORIZON days starting at
        end_date_exclusive_start (a np.datetime64)."""
        enc_y_b, enc_x_b, dec_x_b, ph_b, med_b, dec_dates_b = [], [], [], [], [], []
        for ph, med in keys:
            data = series_data[(ph, med)]
            enc_start_idx = np.searchsorted(data["date"], end_date_exclusive_start) - LOOKBACK
            enc_y_b.append(data["y_log"][enc_start_idx:enc_start_idx + LOOKBACK])
            enc_x_b.append(data["X"][enc_start_idx:enc_start_idx + LOOKBACK])
            dec_start_idx = enc_start_idx + LOOKBACK
            dec_x_b.append(data["X"][dec_start_idx:dec_start_idx + HORIZON])
            dec_dates_b.append(data["date"][dec_start_idx:dec_start_idx + HORIZON])
            ph_b.append(ph_to_idx[ph])
            med_b.append(med_to_idx[med])
        with torch.no_grad():
            pred = model(
                torch.tensor(np.stack(enc_y_b)), torch.tensor(np.stack(enc_x_b)), torch.tensor(np.stack(dec_x_b)),
                torch.tensor(ph_b, dtype=torch.long), torch.tensor(med_b, dtype=torch.long),
            ).numpy()
        rows = []
        for i, (ph, med) in enumerate(keys):
            p50 = np.expm1(pred[i])
            p10 = np.expm1(pred[i] - z80 * sigma_h)
            p90 = np.expm1(pred[i] + z80 * sigma_h)
            for h in range(HORIZON):
                rows.append({"date": dec_dates_b[i][h], "pharmacy_id": ph, "med_id": med,
                             "p10": max(p10[h], 0.0), "p50": max(p50[h], 0.0), "p90": max(p90[h], 0.0)})
        return pd.DataFrame(rows)

    all_keys = list(series_data.keys())

    print("Rolling forward over the 30-day backtest window...")
    backtest_result = infer_window(backtest_start_np, all_keys)
    is_closed_lookup = df.set_index(["date", "pharmacy_id", "med_id"])["is_closed"]
    backtest_result = backtest_result.merge(
        is_closed_lookup.rename("is_closed").reset_index(), on=["date", "pharmacy_id", "med_id"], how="left"
    )
    backtest_result.loc[backtest_result["is_closed"] == 1, ["p10", "p50", "p90"]] = 0.0
    actuals = df[df["is_backtest"] == 1][["date", "pharmacy_id", "med_id", "units_sold"]].rename(columns={"units_sold": "actual"})
    backtest_out = backtest_result.merge(actuals, on=["date", "pharmacy_id", "med_id"], how="left")
    backtest_out = backtest_out[["date", "pharmacy_id", "med_id", "actual", "p10", "p50", "p90"]]
    backtest_out["model"] = MODEL_NAME
    common.save_forecast(MODEL_NAME, backtest_out, "backtest")

    m = common.point_metrics(backtest_out["actual"], backtest_out["p50"])
    print(f"  backtest MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} MAPE={m['MAPE']:.3f} WAPE={m['WAPE']:.3f}")

    print("Rolling forward over the true future 30-day window...")
    future_start_np = np.datetime64(cfg.FUTURE_START)
    future_result = infer_window(future_start_np, all_keys)
    future_is_closed = future_df.set_index(["date", "pharmacy_id", "med_id"])["is_closed"]
    future_result = future_result.merge(
        future_is_closed.rename("is_closed").reset_index(), on=["date", "pharmacy_id", "med_id"], how="left"
    )
    future_result.loc[future_result["is_closed"] == 1, ["p10", "p50", "p90"]] = 0.0
    future_out = future_result[["date", "pharmacy_id", "med_id", "p10", "p50", "p90"]].copy()
    future_out["model"] = MODEL_NAME
    common.save_forecast(MODEL_NAME, future_out, "future")

    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
