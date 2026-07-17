"""Shared constants and paths for the pharmacy demand forecasting pipeline."""
from pathlib import Path
import datetime as dt

ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42

N_PHARMACIES = 15
N_MEDICATIONS = 30

HISTORY_DAYS = 900
FORECAST_HORIZON = 30

# Historical/actual data: [HIST_START, HIST_END], HIST_END = yesterday.
HIST_START = dt.date.today() - dt.timedelta(days=HISTORY_DAYS)
HIST_END = dt.date.today() - dt.timedelta(days=1)

# Genuine forward-looking forecast window: [FUTURE_START, FUTURE_END] = today..today+29.
# No actual sales exist here -- only "known future" covariates (weather/flu/holiday
# projections) are generated, and models roll forward into it for the real deliverable.
FUTURE_START = dt.date.today()
FUTURE_END = FUTURE_START + dt.timedelta(days=FORECAST_HORIZON - 1)

# Backwards-compatible aliases used by regional-signal generation, which spans
# both historical and future dates.
START_DATE = HIST_START
END_DATE = FUTURE_END

# last FORECAST_HORIZON days of *historical* data are held out for backtest metrics
BACKTEST_START = HIST_END - dt.timedelta(days=FORECAST_HORIZON - 1)

LAG_DAYS = [1, 7, 14, 28]
ROLLING_WINDOWS = [7, 14, 28]

QUANTILES = [0.1, 0.5, 0.9]

CATEGORIES = [
    "flu_cold",
    "antibiotics",
    "allergy",
    "pain_relief",
    "chronic",
    "other",
]

REGIONS = ["Northeast", "Midwest", "South", "West"]

STORE_TYPES = ["urban", "suburban", "rural"]
