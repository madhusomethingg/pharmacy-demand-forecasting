"""Pharmacy Demand Forecasting dashboard.

Reads precomputed pipeline outputs only (no live training). Run:
    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

import config as cfg

st.set_page_config(page_title="Pharmacy Demand Forecasting", layout="wide", page_icon="💊")

MODEL_LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "prophet": "Prophet", "lstm": "LSTM", "tft": "TFT"}


@st.cache_data
def load_data():
    forecasts = pd.read_parquet(cfg.PROCESSED_DIR / "forecasts.parquet")
    forecasts["date"] = pd.to_datetime(forecasts["date"])
    sales = pd.read_parquet(cfg.RAW_DIR / "sales.parquet")
    sales["date"] = pd.to_datetime(sales["date"])
    pharmacies = pd.read_csv(cfg.RAW_DIR / "pharmacies.csv")
    medications = pd.read_csv(cfg.RAW_DIR / "medications.csv")
    leaderboard = pd.read_csv(cfg.REPORTS_DIR / "model_comparison.csv")
    best_model = pd.read_csv(cfg.REPORTS_DIR / "best_model_per_series.csv")
    return forecasts, sales, pharmacies, medications, leaderboard, best_model


forecasts, sales, pharmacies, medications, leaderboard, best_model = load_data()

current_stock = (
    sales[sales["date"] == sales["date"].max()][["pharmacy_id", "med_id", "on_hand"]]
    .rename(columns={"on_hand": "current_stock"})
)


@st.cache_data
def compute_stockout_alerts(_forecasts, _current_stock, model_choice):
    future = _forecasts[(_forecasts["kind"] == "future")]
    if model_choice == "best":
        future = future.merge(best_model[["pharmacy_id", "med_id", "best_model"]], on=["pharmacy_id", "med_id"])
        future = future[future["model"] == future["best_model"]]
    else:
        future = future[future["model"] == model_choice]
    future = future.sort_values(["pharmacy_id", "med_id", "date"])
    future["cum_p50"] = future.groupby(["pharmacy_id", "med_id"])["p50"].cumsum()
    future = future.merge(_current_stock, on=["pharmacy_id", "med_id"], how="left")
    future["current_stock"] = future["current_stock"].fillna(0)
    future["projected_remaining"] = future["current_stock"] - future["cum_p50"]

    rows = []
    for (ph, med), g in future.groupby(["pharmacy_id", "med_id"]):
        g = g.sort_values("date")
        stockout_rows = g[g["projected_remaining"] <= 0]
        if len(stockout_rows) == 0:
            continue
        first = stockout_rows.iloc[0]
        days_to_stockout = (first["date"] - g["date"].min()).days + 1
        if days_to_stockout <= 7:
            severity = "Critical"
        elif days_to_stockout <= 14:
            severity = "High"
        else:
            severity = "Medium"
        rows.append({
            "pharmacy_id": ph, "med_id": med, "days_to_stockout": days_to_stockout,
            "stockout_date": first["date"].date(), "current_stock": round(g["current_stock"].iloc[0], 1),
            "forecast_30d_demand": round(g["p50"].sum(), 1), "severity": severity,
        })
    cols = ["pharmacy_id", "med_id", "days_to_stockout", "stockout_date", "current_stock", "forecast_30d_demand", "severity"]
    return pd.DataFrame(rows, columns=cols)


st.title("💊 Pharmacy Demand Forecasting")
st.caption(
    "30-day medication demand forecasts across pharmacies · 5 models (XGBoost, LightGBM, Prophet, LSTM, TFT) · "
    "synthetic data mimicking M5/Kaggle pharmacy sales, CDC flu surveillance, weather, and real US holidays — see README for details."
)

with st.sidebar:
    st.header("Filters")
    model_options = ["best"] + list(MODEL_LABELS.keys())
    model_choice = st.selectbox(
        "Model", model_options, format_func=lambda m: "Best per series (auto)" if m == "best" else MODEL_LABELS[m]
    )
    region_filter = st.multiselect("Region", sorted(pharmacies["region"].unique()), default=[])
    pharmacy_pool = pharmacies if not region_filter else pharmacies[pharmacies["region"].isin(region_filter)]
    pharmacy_choice = st.selectbox(
        "Pharmacy", pharmacy_pool["pharmacy_id"], format_func=lambda p: pharmacy_pool.set_index("pharmacy_id").loc[p, "name"]
    )
    category_filter = st.selectbox("Category", ["All"] + sorted(medications["category"].unique()))
    med_pool = medications if category_filter == "All" else medications[medications["category"] == category_filter]
    med_choice = st.selectbox("Medication", med_pool["med_id"], format_func=lambda m: med_pool.set_index("med_id").loc[m, "name"])

tab_overview, tab_forecast, tab_alerts, tab_leaderboard = st.tabs(
    ["Overview", "Demand Forecast", "Stockout Alerts", "Model Leaderboard"]
)

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with tab_overview:
    alerts_all = compute_stockout_alerts(forecasts, current_stock, model_choice)
    alerts_by_ph = alerts_all.groupby("pharmacy_id").size().rename("alert_count")
    map_df = pharmacies.merge(alerts_by_ph, on="pharmacy_id", how="left").fillna({"alert_count": 0})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pharmacies", len(pharmacies))
    c2.metric("Medications tracked", len(medications))
    c3.metric("Active stockout alerts", int(len(alerts_all)))
    c4.metric("Critical alerts", int((alerts_all["severity"] == "Critical").sum()) if len(alerts_all) else 0)

    col_map, col_trend = st.columns([1, 1])
    with col_map:
        st.subheader("Pharmacy network")
        fig_map = px.scatter_mapbox(
            map_df, lat="lat", lon="lon", size=(map_df["alert_count"] + 1),
            color="alert_count", color_continuous_scale="OrRd", hover_name="name",
            hover_data={"region": True, "store_type": True, "alert_count": True, "lat": False, "lon": False},
            zoom=3, height=420,
        )
        fig_map.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig_map, use_container_width=True)

    with col_trend:
        st.subheader("Aggregate demand (last 120 days + 30-day forecast)")
        recent_actual = sales[sales["date"] >= sales["date"].max() - pd.Timedelta(days=119)]
        daily_actual = recent_actual.groupby("date")["units_sold"].sum().reset_index()
        if model_choice == "best":
            fut = forecasts[forecasts["kind"] == "future"].merge(
                best_model[["pharmacy_id", "med_id", "best_model"]], on=["pharmacy_id", "med_id"]
            )
            fut = fut[fut["model"] == fut["best_model"]]
        else:
            fut = forecasts[(forecasts["kind"] == "future") & (forecasts["model"] == model_choice)]
        daily_future = fut.groupby("date")[["p10", "p50", "p90"]].sum().reset_index()

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(x=daily_actual["date"], y=daily_actual["units_sold"], name="Actual", line=dict(color="#1f77b4")))
        fig_trend.add_trace(go.Scatter(x=daily_future["date"], y=daily_future["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_trend.add_trace(go.Scatter(x=daily_future["date"], y=daily_future["p10"], fill="tonexty", fillcolor="rgba(255,127,14,0.2)", line=dict(width=0), name="P10-P90"))
        fig_trend.add_trace(go.Scatter(x=daily_future["date"], y=daily_future["p50"], name="Forecast (P50)", line=dict(color="#ff7f0e", dash="dash")))
        fig_trend.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_trend, use_container_width=True)

# ---------------------------------------------------------------------------
# Demand Forecast
# ---------------------------------------------------------------------------
with tab_forecast:
    ph_name = pharmacies.set_index("pharmacy_id").loc[pharmacy_choice, "name"]
    med_name = medications.set_index("med_id").loc[med_choice, "name"]
    effective_model = model_choice
    if model_choice == "best":
        match = best_model[(best_model["pharmacy_id"] == pharmacy_choice) & (best_model["med_id"] == med_choice)]
        effective_model = match["best_model"].iloc[0] if len(match) else "lightgbm"
    st.subheader(f"{ph_name} — {med_name}")
    st.caption(f"Model: {MODEL_LABELS[effective_model]}" + (" (auto-selected as best for this series)" if model_choice == "best" else ""))

    hist = sales[(sales["pharmacy_id"] == pharmacy_choice) & (sales["med_id"] == med_choice)].sort_values("date")
    hist = hist[hist["date"] >= hist["date"].max() - pd.Timedelta(days=89)]

    series_fc = forecasts[
        (forecasts["pharmacy_id"] == pharmacy_choice) & (forecasts["med_id"] == med_choice) & (forecasts["model"] == effective_model)
    ].sort_values("date")
    backtest_fc = series_fc[series_fc["kind"] == "backtest"]
    future_fc = series_fc[series_fc["kind"] == "future"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["units_sold"], name="Actual", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=backtest_fc["date"], y=backtest_fc["p50"], name="Backtest prediction", line=dict(color="#2ca02c", dash="dot")))

    fc_x = future_fc["date"]
    fig.add_trace(go.Scatter(x=fc_x, y=future_fc["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc_x, y=future_fc["p10"], fill="tonexty", fillcolor="rgba(255,127,14,0.25)", line=dict(width=0), name="P10-P90 confidence interval"))
    fig.add_trace(go.Scatter(x=fc_x, y=future_fc["p50"], name="Forecast (P50)", line=dict(color="#ff7f0e")))
    fig.add_vline(x=pd.Timestamp(cfg.FUTURE_START), line_dash="dash", line_color="gray", annotation_text="today")
    fig.update_layout(height=480, xaxis_title="Date", yaxis_title="Units sold", legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    m = {
        "MAE": round(float(np.mean(np.abs(backtest_fc["actual"] - backtest_fc["p50"]))), 2) if len(backtest_fc) else None,
        "30-day forecast total (P50)": round(float(future_fc["p50"].sum()), 1) if len(future_fc) else None,
        "Current stock": round(float(current_stock[(current_stock.pharmacy_id == pharmacy_choice) & (current_stock.med_id == med_choice)]["current_stock"].sum()), 1),
    }
    c1, c2, c3 = st.columns(3)
    c1.metric("Backtest MAE (this series)", m["MAE"])
    c2.metric("30-day forecast total", m["30-day forecast total (P50)"])
    c3.metric("Current stock on hand", m["Current stock"])

# ---------------------------------------------------------------------------
# Stockout Alerts
# ---------------------------------------------------------------------------
with tab_alerts:
    st.subheader("Stockout risk in the next 30 days")
    st.caption("Flags a pharmacy/medication when cumulative forecasted demand (P50) is projected to exceed current on-hand stock, assuming no reorder.")
    alerts = compute_stockout_alerts(forecasts, current_stock, model_choice)
    if len(alerts) == 0:
        st.success("No stockout risks detected in the current forecast window.")
    else:
        alerts = alerts.merge(pharmacies[["pharmacy_id", "name", "region"]], on="pharmacy_id")
        alerts = alerts.merge(medications[["med_id", "name", "category"]], on="med_id", suffixes=("_pharmacy", "_med"))
        alerts = alerts.rename(columns={"name_pharmacy": "pharmacy", "name_med": "medication"})
        severity_order = {"Critical": 0, "High": 1, "Medium": 2}
        alerts["_sort"] = alerts["severity"].map(severity_order)
        alerts = alerts.sort_values(["_sort", "days_to_stockout"]).drop(columns="_sort")

        severities = st.multiselect("Severity", ["Critical", "High", "Medium"], default=["Critical", "High", "Medium"])
        display = alerts[alerts["severity"].isin(severities)]

        def highlight_severity(row):
            color = {"Critical": "#ffcccc", "High": "#ffe0b3", "Medium": "#fff5cc"}[row["severity"]]
            return [f"background-color: {color}"] * len(row)

        st.dataframe(
            display[["severity", "pharmacy", "region", "medication", "category", "days_to_stockout", "stockout_date", "current_stock", "forecast_30d_demand"]]
            .style.apply(highlight_severity, axis=1),
            use_container_width=True, height=500,
        )

# ---------------------------------------------------------------------------
# Model Leaderboard
# ---------------------------------------------------------------------------
with tab_leaderboard:
    st.subheader("Backtest performance (last 30 known days)")
    lb = leaderboard.copy()
    lb["model"] = lb["model"].map(MODEL_LABELS)
    c1, c2 = st.columns(2)
    with c1:
        fig_wape = px.bar(lb.sort_values("WAPE"), x="model", y="WAPE", color="model", title="WAPE (lower is better)")
        fig_wape.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig_wape, use_container_width=True)
    with c2:
        fig_cov = px.bar(lb.sort_values("coverage_80pct_interval", ascending=False), x="model", y="coverage_80pct_interval", color="model", title="80% interval coverage (target = 0.80)")
        fig_cov.add_hline(y=0.8, line_dash="dash", line_color="gray")
        fig_cov.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig_cov, use_container_width=True)

    st.dataframe(lb.set_index("model").round(3), use_container_width=True)

    st.subheader("Best model per series (win counts)")
    win_counts = best_model["best_model"].map(MODEL_LABELS).value_counts().reset_index()
    win_counts.columns = ["model", "series_won"]
    fig_wins = px.bar(win_counts, x="model", y="series_won", color="model")
    fig_wins.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig_wins, use_container_width=True)
