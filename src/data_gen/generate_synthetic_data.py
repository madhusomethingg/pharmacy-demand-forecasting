"""
Generates a realistic synthetic pharmacy demand dataset that mimics the
structure of the requested real-world sources:

  - M5 / Kaggle Pharmacy Sales -> long-format daily sales per (store, item)
  - CDC FluView ILINet        -> a per-region seasonal "flu index" time series
  - A weather API              -> per-region daily temperature/precipitation
  - Holidays                   -> REAL US holidays via the `holidays` package
  - Insurance trends            -> a slow-moving per-region coverage index

No network access or API keys are used. See README for what's real vs simulated.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import holidays as holidays_lib

import config as cfg

rng = np.random.default_rng(cfg.SEED)

# Regional signals (flu/weather/insurance/holidays) span history + the true future
# forecast window, so models can roll forward using "known future" covariates.
DATES_FULL = pd.date_range(cfg.START_DATE, cfg.END_DATE, freq="D")
# Sales are only simulated for the historical/actual window -- the future window
# has no ground truth, that's what the models predict.
DATES_HIST = pd.date_range(cfg.HIST_START, cfg.HIST_END, freq="D")
DATES = DATES_FULL  # used by the regional-signal builders below

# ---------------------------------------------------------------------------
# Dimension tables
# ---------------------------------------------------------------------------

def build_pharmacies() -> pd.DataFrame:
    region_bounds = {
        # rough continental-US lat/lon boxes, just for a flavorful map view
        "Northeast": ((40.0, 45.0), (-79.0, -70.0)),
        "Midwest": ((39.0, 46.0), (-97.0, -84.0)),
        "South": ((26.0, 36.0), (-97.0, -78.0)),
        "West": ((33.0, 47.0), (-123.0, -108.0)),
    }
    rows = []
    for i in range(cfg.N_PHARMACIES):
        region = cfg.REGIONS[i % len(cfg.REGIONS)]
        store_type = rng.choice(cfg.STORE_TYPES, p=[0.4, 0.4, 0.2])
        (lat_lo, lat_hi), (lon_lo, lon_hi) = region_bounds[region]
        rows.append(
            {
                "pharmacy_id": f"PH{i+1:03d}",
                "name": f"{region} Pharmacy #{i+1}",
                "region": region,
                "store_type": store_type,
                "nearby_clinics": int(rng.poisson(3 if store_type == "urban" else 1.2)),
                "lat": round(rng.uniform(lat_lo, lat_hi), 4),
                "lon": round(rng.uniform(lon_lo, lon_hi), 4),
                "pharmacy_scale": round(rng.normal(
                    1.3 if store_type == "urban" else (1.0 if store_type == "suburban" else 0.7),
                    0.1,
                ), 3),
            }
        )
    return pd.DataFrame(rows)


CATEGORY_PROFILE = {
    # base_mean: avg daily units sold per pharmacy for a "typical" med in this category
    # flu_sens/weather_sens/holiday_stockup/insurance_sens: effect coefficients
    # annual_peak_day: day-of-year (0-365) where seasonal demand peaks; amplitude of that seasonality
    "flu_cold":    dict(base_mean=9.0, flu_sens=1.6, cold_sens=0.9, holiday_stockup=0.10, insurance_sens=0.3, peak_day=15,  seas_amp=0.65),
    "antibiotics": dict(base_mean=6.0, flu_sens=0.9, cold_sens=0.3, holiday_stockup=0.05, insurance_sens=0.4, peak_day=20,  seas_amp=0.35),
    "allergy":     dict(base_mean=5.5, flu_sens=0.05, cold_sens=-0.1, holiday_stockup=0.05, insurance_sens=0.2, peak_day=120, seas_amp=0.55),
    "pain_relief": dict(base_mean=7.5, flu_sens=0.15, cold_sens=0.1, holiday_stockup=0.15, insurance_sens=0.2, peak_day=200, seas_amp=0.15),
    "chronic":     dict(base_mean=11.0, flu_sens=0.0, cold_sens=0.0, holiday_stockup=0.35, insurance_sens=0.6, peak_day=0,   seas_amp=0.05),
    "other":       dict(base_mean=4.0, flu_sens=0.1, cold_sens=0.05, holiday_stockup=0.10, insurance_sens=0.25, peak_day=0,  seas_amp=0.10),
}

MED_NAMES = {
    "flu_cold": ["Oseltamivir", "Cold & Flu Relief", "Cough Suppressant", "Decongestant DM", "Flu Combo Tabs"],
    "antibiotics": ["Amoxicillin", "Azithromycin", "Cephalexin", "Doxycycline", "Ciprofloxacin"],
    "allergy": ["Cetirizine", "Loratadine", "Fluticasone Nasal", "Fexofenadine", "Montelukast"],
    "pain_relief": ["Ibuprofen", "Acetaminophen", "Naproxen", "Aspirin", "Tramadol"],
    "chronic": ["Metformin", "Atorvastatin", "Lisinopril", "Insulin Glargine", "Levothyroxine"],
    "other": ["Omeprazole", "Multivitamin", "Vitamin D3", "Albuterol Inhaler", "Melatonin"],
}


def build_medications() -> pd.DataFrame:
    rows = []
    mid = 1
    for cat in cfg.CATEGORIES:
        for name in MED_NAMES[cat]:
            profile = CATEGORY_PROFILE[cat]
            rows.append(
                {
                    "med_id": f"MED{mid:03d}",
                    "name": name,
                    "category": cat,
                    "base_mean": profile["base_mean"] * rng.uniform(0.75, 1.25),
                    "flu_sens": profile["flu_sens"] * rng.uniform(0.8, 1.2),
                    "cold_sens": profile["cold_sens"] * rng.uniform(0.8, 1.2),
                    "holiday_stockup": profile["holiday_stockup"],
                    "insurance_sens": profile["insurance_sens"],
                    "peak_day": profile["peak_day"],
                    "seas_amp": profile["seas_amp"],
                }
            )
            mid += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Regional signals: flu index, weather, insurance trend
# ---------------------------------------------------------------------------

def build_flu_index() -> pd.DataFrame:
    """CDC-ILINet-like weighted-influenza-like-illness percentage per region."""
    doy = DATES.dayofyear.values
    rows = []
    for region in cfg.REGIONS:
        region_severity = rng.uniform(0.85, 1.25)  # some regions get hit harder
        # seasonal curve peaking early-mid January, trough in summer
        seasonal = 1.0 + 3.2 * np.exp(-0.5 * ((((doy - 10 + 182) % 365) - 182) / 35) ** 2)
        # year-to-year severity multiplier (e.g. a bad flu season)
        years = DATES.year.values
        year_mult = pd.Series(years).map(
            {y: rng.uniform(0.7, 1.6) for y in np.unique(years)}
        ).values
        noise = rng.normal(0, 0.15, size=len(DATES))
        flu_index = np.clip(seasonal * year_mult * region_severity + noise, 0.3, 9.0)
        rows.append(pd.DataFrame({"date": DATES, "region": region, "flu_index": flu_index}))
    return pd.concat(rows, ignore_index=True)


REGION_TEMP_BASE = {"Northeast": 52, "Midwest": 50, "South": 68, "West": 58}
REGION_TEMP_AMP = {"Northeast": 28, "Midwest": 30, "South": 18, "West": 20}


def build_weather() -> pd.DataFrame:
    doy = DATES.dayofyear.values
    rows = []
    for region in cfg.REGIONS:
        base = REGION_TEMP_BASE[region]
        amp = REGION_TEMP_AMP[region]
        # coldest around day 20, warmest around day 200
        seasonal_temp = base - amp * np.cos(2 * np.pi * (doy - 20) / 365)
        temp_noise = rng.normal(0, 5, size=len(DATES))
        temp_f = seasonal_temp + temp_noise
        wet_season = 0.5 + 0.5 * np.sin(2 * np.pi * (doy - 60) / 365)
        precip_mm = rng.gamma(shape=0.6, scale=4.0 * wet_season, size=len(DATES))
        rows.append(
            pd.DataFrame(
                {"date": DATES, "region": region, "temp_f": np.round(temp_f, 1), "precip_mm": np.round(precip_mm, 2)}
            )
        )
    return pd.concat(rows, ignore_index=True)


def build_insurance_trend() -> pd.DataFrame:
    months = pd.date_range(cfg.START_DATE.replace(day=1), cfg.END_DATE, freq="MS")
    rows = []
    for region in cfg.REGIONS:
        idx = 1.0
        vals = []
        for _ in months:
            idx *= (1 + rng.normal(0.002, 0.01))
            idx = float(np.clip(idx, 0.75, 1.35))
            vals.append(idx)
        rows.append(pd.DataFrame({"month": months, "region": region, "insurance_index": vals}))
    return pd.concat(rows, ignore_index=True)


def build_holidays_table() -> pd.DataFrame:
    years = range(cfg.START_DATE.year, cfg.END_DATE.year + 2)
    us_holidays = holidays_lib.US(years=years)
    df = pd.DataFrame(
        [{"date": pd.Timestamp(d), "holiday_name": name} for d, name in sorted(us_holidays.items())]
    )
    df = df[(df["date"] >= pd.Timestamp(cfg.START_DATE)) & (df["date"] <= pd.Timestamp(cfg.END_DATE))]
    CLOSED = ["New Year's Day", "Thanksgiving", "Christmas Day"]
    df["pharmacy_closed"] = df["holiday_name"].apply(lambda n: any(c in n for c in CLOSED))
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Demand simulation
# ---------------------------------------------------------------------------

def simulate_sales(pharmacies, medications, flu_index, weather, insurance_trend, holidays_df) -> pd.DataFrame:
    DATES = DATES_HIST
    DAY_INDEX = np.arange(len(DATES))
    flu_pivot = flu_index.pivot(index="date", columns="region", values="flu_index").reindex(DATES)
    temp_pivot = weather.pivot(index="date", columns="region", values="temp_f").reindex(DATES)
    precip_pivot = weather.pivot(index="date", columns="region", values="precip_mm").reindex(DATES)

    ins = insurance_trend.copy()
    ins["date"] = ins["month"]
    ins_pivot = (
        ins.pivot(index="date", columns="region", values="insurance_index")
        .reindex(DATES)
        .ffill()
        .bfill()
    )

    closed_dates = set(holidays_df.loc[holidays_df["pharmacy_closed"], "date"])
    day_before_holiday = set(d - pd.Timedelta(days=1) for d in holidays_df["date"])
    reduced_dates = set(holidays_df.loc[~holidays_df["pharmacy_closed"], "date"])

    dow = DATES.dayofweek.values  # 0=Mon .. 6=Sun
    weekday_mult = np.array([1.05, 1.05, 1.05, 1.05, 1.10, 0.85, 0.55])[dow]
    trend_growth = 1.0 + 0.00012 * DAY_INDEX  # gentle ~10% growth over full history

    is_closed = DATES.isin(closed_dates)
    is_reduced = DATES.isin(reduced_dates)
    is_pre_holiday = DATES.isin(day_before_holiday)

    all_frames = []
    for _, ph in pharmacies.iterrows():
        region = ph["region"]
        flu = flu_pivot[region].values
        temp = temp_pivot[region].values
        precip = precip_pivot[region].values
        ins_idx = ins_pivot[region].values
        clinic_effect = 1 + 0.03 * ph["nearby_clinics"]
        cold_signal = np.clip((60 - temp) / 60, -0.3, 1.0)
        precip_signal = np.clip(precip / 15, 0, 1.0)

        for _, med in medications.iterrows():
            base = med["base_mean"] * ph["pharmacy_scale"]
            doy = DATES.dayofyear.values
            if med["peak_day"] > 0:
                seasonal = 1.0 + med["seas_amp"] * np.exp(
                    -0.5 * ((((doy - med["peak_day"] + 182) % 365) - 182) / 40) ** 2
                )
            else:
                seasonal = np.ones(len(DATES))

            flu_effect = 1 + med["flu_sens"] * (flu - flu.mean()) / max(flu.std(), 1e-6) * 0.18
            weather_effect = 1 + med["cold_sens"] * cold_signal * 0.5 + 0.05 * precip_signal
            insurance_effect = 1 + med["insurance_sens"] * (ins_idx - 1.0)
            holiday_mult = np.ones(len(DATES))
            holiday_mult[is_pre_holiday] += med["holiday_stockup"]
            holiday_mult[is_reduced] *= 0.6

            lam = (
                base
                * weekday_mult
                * seasonal
                * trend_growth
                * flu_effect
                * weather_effect
                * insurance_effect
                * clinic_effect
                * holiday_mult
            )
            lam = np.clip(lam, 0.05, None)
            lam[is_closed] = 0.0

            # negative-binomial-like overdispersed counts via a gamma-poisson mixture
            dispersion = 6.0
            gamma_shape = dispersion
            gamma_draw = rng.gamma(shape=gamma_shape, scale=np.maximum(lam, 1e-9) / gamma_shape)
            units_sold = rng.poisson(gamma_draw)
            units_sold[is_closed] = 0

            all_frames.append(
                pd.DataFrame(
                    {
                        "date": DATES,
                        "pharmacy_id": ph["pharmacy_id"],
                        "med_id": med["med_id"],
                        "units_sold": units_sold.astype(int),
                    }
                )
            )

    sales = pd.concat(all_frames, ignore_index=True)
    return sales


def simulate_inventory(sales: pd.DataFrame) -> pd.DataFrame:
    """Simple periodic order-up-to-level inventory sim, used only for stockout alerts.

    Reorder day is staggered per series (not all pharmacies reorder on the same day),
    so on any given snapshot date, stock levels sit at different points in their
    replenishment cycle -- otherwise every series would be read on the same day of
    its cycle and alerts would trigger either universally or never.
    """
    out_chunks = []
    for (pharmacy_id, med_id), g in sales.sort_values("date").groupby(["pharmacy_id", "med_id"], sort=False):
        units = g["units_sold"].to_numpy()
        n = len(units)
        on_hand = np.zeros(n)
        avg_demand = max(units[:28].mean() if n >= 28 else units.mean(), 0.5)
        offset = sum(ord(c) for c in pharmacy_id + med_id) % 7
        stock = avg_demand * 36
        pending_delivery = {}
        for t in range(n):
            if t in pending_delivery:
                stock += pending_delivery.pop(t)
            stock = max(stock - units[t], 0.0)
            on_hand[t] = stock
            if (t - offset) % 7 == 0:
                recent = units[max(0, t - 27) : t + 1]
                avg_recent = max(recent.mean() if len(recent) else avg_demand, 0.5)
                # order-up-to level covers ~34 days of trailing demand: comfortably more than the
                # 30-day forecast horizon under stable demand, so alerts mostly fire on real demand
                # upswings (flu surges, holiday stock-ups, growth trend) that outpace the reorder point.
                order_up_to = avg_recent * 36
                order_qty = max(order_up_to - stock, 0.0)
                if order_qty > 0:
                    pending_delivery[t + 2] = pending_delivery.get(t + 2, 0) + order_qty
        out_chunks.append(pd.DataFrame({"date": g["date"].values, "pharmacy_id": pharmacy_id, "med_id": med_id, "on_hand": np.round(on_hand, 1)}))
    return pd.concat(out_chunks, ignore_index=True)


def main():
    print("Building dimension tables...")
    pharmacies = build_pharmacies()
    medications = build_medications()

    print("Building regional signals (flu index, weather, insurance trend)...")
    flu_index = build_flu_index()
    weather = build_weather()
    insurance_trend = build_insurance_trend()
    holidays_df = build_holidays_table()

    print(f"Simulating daily sales for {len(pharmacies)} pharmacies x {len(medications)} medications "
          f"x {len(DATES_HIST)} historical days = {len(pharmacies) * len(medications) * len(DATES_HIST):,} rows "
          f"(future window {cfg.FUTURE_START}..{cfg.FUTURE_END} has covariates only, no sales)...")
    sales = simulate_sales(pharmacies, medications, flu_index, weather, insurance_trend, holidays_df)

    print("Simulating inventory / stockout dynamics...")
    inventory = simulate_inventory(sales)
    sales = sales.merge(inventory, on=["date", "pharmacy_id", "med_id"], how="left")

    pharmacies.to_csv(cfg.RAW_DIR / "pharmacies.csv", index=False)
    medications.to_csv(cfg.RAW_DIR / "medications.csv", index=False)
    flu_index.to_csv(cfg.RAW_DIR / "flu_index.csv", index=False)
    weather.to_csv(cfg.RAW_DIR / "weather.csv", index=False)
    insurance_trend.to_csv(cfg.RAW_DIR / "insurance_trend.csv", index=False)
    holidays_df.to_csv(cfg.RAW_DIR / "holidays.csv", index=False)
    sales.to_parquet(cfg.RAW_DIR / "sales.parquet", index=False)

    print("\nSanity checks:")
    print(f"  sales rows: {len(sales):,}")
    print(f"  date range: {sales['date'].min().date()} .. {sales['date'].max().date()}")
    print(f"  units_sold stats:\n{sales['units_sold'].describe()}")
    print(f"  pct zero-sale days (incl. closures): {(sales['units_sold'] == 0).mean():.3f}")
    print(f"  on_hand stats:\n{sales['on_hand'].describe()}")
    print("\nDone. Wrote raw data to", cfg.RAW_DIR)


if __name__ == "__main__":
    main()
