#!/usr/bin/env bash
# Runs the full pipeline end to end: synthetic data -> features -> 5 models -> leaderboard.
# Usage: ./scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  echo "Virtualenv not found at .venv -- create it first:"
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo "== 1/7 Generating synthetic data =="
$PY src/data_gen/generate_synthetic_data.py

echo "== 2/7 Building features =="
$PY src/features/build_features.py

echo "== 3/7 Training XGBoost =="
$PY src/models/xgboost_model.py

echo "== 4/7 Training LightGBM =="
$PY src/models/lightgbm_model.py

echo "== 5/7 Training Prophet (per-series, parallel) =="
$PY src/models/prophet_model.py

echo "== 6/7 Training LSTM =="
$PY src/models/lstm_model.py

echo "== 6.5/7 Training TFT =="
$PY src/models/tft_model.py

echo "== 7/7 Building leaderboard + dashboard artifacts =="
$PY src/evaluate.py

echo
echo "Done. Launch the dashboard with:"
echo "  .venv/bin/streamlit run dashboard/app.py"
