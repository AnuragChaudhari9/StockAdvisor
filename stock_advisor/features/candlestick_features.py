from __future__ import annotations

import numpy as np
import pandas as pd


def add_candlestick_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple manually calculated candlestick features."""
    if df.empty:
        return df.copy()

    result = df.copy()
    result["body_size"] = (result["Close"] - result["Open"]).abs()
    result["candle_range"] = (result["High"] - result["Low"]).replace(0, np.nan)
    result["upper_wick"] = result["High"] - result[["Open", "Close"]].max(axis=1)
    result["lower_wick"] = result[["Open", "Close"]].min(axis=1) - result["Low"]
    result["is_bullish"] = (result["Close"] > result["Open"]).astype(int)
    result["is_bearish"] = (result["Close"] < result["Open"]).astype(int)
    result["is_doji"] = (result["body_size"] <= 0.1 * result["candle_range"]).astype(int)
    result["is_hammer"] = (
        (result["lower_wick"] >= 2 * result["body_size"])
        & (result["upper_wick"] <= result["body_size"])
        & (result["body_size"] > 0)
    ).astype(int)

    previous_open = result["Open"].shift(1)
    previous_close = result["Close"].shift(1)
    result["is_bullish_engulfing"] = (
        (result["Close"] > result["Open"])
        & (previous_close < previous_open)
        & (result["Open"] <= previous_close)
        & (result["Close"] >= previous_open)
    ).astype(int)
    result["is_bearish_engulfing"] = (
        (result["Close"] < result["Open"])
        & (previous_close > previous_open)
        & (result["Open"] >= previous_close)
        & (result["Close"] <= previous_open)
    ).astype(int)
    return result
