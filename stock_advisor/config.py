from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODEL_DIR = BASE_DIR / "ml" / "model_store"
MODEL_PATH = MODEL_DIR / "stock_model.joblib"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.joblib"
DEFAULT_PERIOD = "1y"
DEFAULT_INTERVAL = "1d"
BENCHMARK_TICKER = "^NSEI"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
LLM_ENABLED_DEFAULT = os.getenv("LLM_ENABLED", "true").lower() in {"1", "true", "yes", "on"}

MODE_SETTINGS = {
    "intraday": {
        "period": "5d",
        "interval": "15m",
        "holding_days": 1,
        "horizon_label": "same trading day",
        "review_time": "15:10 IST",
        "entry_style": "Use only if price action confirms after the first 15 to 30 minutes.",
    },
    "short_term": {
        "period": "1y",
        "interval": "1d",
        "holding_days": 10,
        "horizon_label": "5 to 15 trading days",
        "review_time": "end of day",
        "entry_style": "Prefer current price or a controlled pullback near the 20 EMA.",
    },
    "mid_term": {
        "period": "2y",
        "interval": "1d",
        "holding_days": 45,
        "horizon_label": "4 to 12 weeks",
        "review_time": "weekly close",
        "entry_style": "Prefer staged entries and avoid chasing extended candles.",
    },
}

RISK_SETTINGS = {
    "low": 0.005,
    "medium": 0.01,
    "high": 0.02,
}

NIFTY_50_TICKERS = [
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "APOLLOHOSP.NS",
    "ASIANPAINT.NS",
    "AXISBANK.NS",
    "BAJAJ-AUTO.NS",
    "BAJFINANCE.NS",
    "BAJAJFINSV.NS",
    "BPCL.NS",
    "BHARTIARTL.NS",
    "BRITANNIA.NS",
    "CIPLA.NS",
    "COALINDIA.NS",
    "DIVISLAB.NS",
    "DRREDDY.NS",
    "EICHERMOT.NS",
    "GRASIM.NS",
    "HCLTECH.NS",
    "HDFCBANK.NS",
    "HDFCLIFE.NS",
    "HEROMOTOCO.NS",
    "HINDALCO.NS",
    "HINDUNILVR.NS",
    "ICICIBANK.NS",
    "ITC.NS",
    "INDUSINDBK.NS",
    "INFY.NS",
    "JSWSTEEL.NS",
    "KOTAKBANK.NS",
    "LT.NS",
    "M&M.NS",
    "MARUTI.NS",
    "NTPC.NS",
    "NESTLEIND.NS",
    "ONGC.NS",
    "POWERGRID.NS",
    "RELIANCE.NS",
    "SBILIFE.NS",
    "SBIN.NS",
    "SUNPHARMA.NS",
    "TCS.NS",
    "TATACONSUM.NS",
    "TATAMOTORS.NS",
    "TATASTEEL.NS",
    "TECHM.NS",
    "TITAN.NS",
    "ULTRACEMCO.NS",
    "UPL.NS",
    "WIPRO.NS",
]
