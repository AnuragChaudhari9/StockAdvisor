from __future__ import annotations

import numpy as np
import pandas as pd


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["daily_return"] = result["Close"].pct_change()
    result["return_5d"] = result["Close"].pct_change(5)
    result["return_10d"] = result["Close"].pct_change(10)
    return result


def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["ema_20"] = result["Close"].ewm(span=20, adjust=False).mean()
    result["ema_50"] = result["Close"].ewm(span=50, adjust=False).mean()
    result["ema_20_gap"] = (result["Close"] - result["ema_20"]) / result["ema_20"]
    result["ema_50_gap"] = (result["Close"] - result["ema_50"]) / result["ema_50"]
    return result


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    result = df.copy()
    delta = result["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    result[f"rsi_{period}"] = result[f"rsi_{period}"].fillna(50)
    return result


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    ema_12 = result["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = result["Close"].ewm(span=26, adjust=False).mean()
    result["macd"] = ema_12 - ema_26
    result["macd_signal"] = result["macd"].ewm(span=9, adjust=False).mean()
    result["macd_hist"] = result["macd"] - result["macd_signal"]
    return result


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    result = df.copy()
    previous_close = result["Close"].shift(1)
    true_range = pd.concat(
        [
            result["High"] - result["Low"],
            (result["High"] - previous_close).abs(),
            (result["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    result[f"atr_{period}"] = true_range.rolling(period).mean()
    return result


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    avg_volume = result["Volume"].rolling(20).mean()
    result["volume_ratio"] = result["Volume"] / avg_volume.replace(0, np.nan)
    return result


def build_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build all technical indicators used by the advisor."""
    if df.empty:
        return df.copy()
    result = df.sort_values("Date").copy()
    result = add_returns(result)
    result = add_moving_averages(result)
    result = add_rsi(result)
    result = add_macd(result)
    result = add_atr(result)
    result = add_volume_features(result)
    return result
