from __future__ import annotations

import numpy as np
import pandas as pd

from features.technical_features import build_technical_features


def add_multi_timeframe_features(row: pd.DataFrame, daily_df: pd.DataFrame, intraday_df: pd.DataFrame) -> pd.DataFrame:
    """Add daily context and intraday timing features to the latest stock row."""
    if row.empty:
        return row

    result = row.copy()
    daily_context = _daily_context(daily_df)
    intraday_context = _intraday_context(intraday_df, daily_context.get("previous_daily_close"))

    for key, value in {**daily_context, **intraday_context}.items():
        result[key] = value

    intraday_close = _safe_float(intraday_context.get("intraday_close"), 0)
    intraday_atr = _safe_float(intraday_context.get("intraday_atr_14"), 0)

    if intraday_close > 0:
        result["close"] = intraday_context["intraday_close"]
        result["Close"] = intraday_context["intraday_close"]

    if intraday_atr > 0:
        result["risk_atr"] = intraday_context["intraday_atr_14"]
    else:
        result["risk_atr"] = result.get("atr_14", pd.Series([0])).iloc[0]

    return result


def _daily_context(daily_df: pd.DataFrame) -> dict:
    if daily_df.empty:
        return {
            "daily_trend_score": 50.0,
            "daily_support_20d": None,
            "daily_resistance_20d": None,
            "distance_to_support": None,
            "distance_to_resistance": None,
            "daily_atr_pct": None,
            "previous_daily_close": None,
        }

    features = build_technical_features(daily_df).dropna(subset=["Close", "ema_20", "ema_50"])
    if features.empty:
        return {
            "daily_trend_score": 50.0,
            "daily_support_20d": None,
            "daily_resistance_20d": None,
            "distance_to_support": None,
            "distance_to_resistance": None,
            "daily_atr_pct": None,
            "previous_daily_close": None,
        }

    latest = features.iloc[-1]
    close = float(latest["Close"])
    support_20d = float(features["Low"].tail(20).min())
    resistance_20d = float(features["High"].tail(20).max())
    atr = _safe_float(latest.get("atr_14"), 0)
    rsi = _safe_float(latest.get("rsi_14"), 50)
    return_5d = _safe_float(latest.get("return_5d"), 0)
    return_10d = _safe_float(latest.get("return_10d"), 0)
    ema_20_gap = _safe_float(latest.get("ema_20_gap"), 0)
    ema_50_gap = _safe_float(latest.get("ema_50_gap"), 0)

    trend_points = 0
    trend_points += 1 if ema_20_gap > 0 else 0
    trend_points += 1 if ema_50_gap > 0 else 0
    trend_points += 1 if return_5d > 0 else 0
    trend_points += 1 if return_10d > 0 else 0
    trend_points += 1 if 45 <= rsi <= 70 else 0

    previous_close = float(features["Close"].iloc[-2]) if len(features) > 1 else close
    return {
        "daily_trend_score": round((trend_points / 5) * 100, 2),
        "daily_support_20d": round(support_20d, 2),
        "daily_resistance_20d": round(resistance_20d, 2),
        "distance_to_support": round((close - support_20d) / close, 4) if close > 0 else None,
        "distance_to_resistance": round((resistance_20d - close) / close, 4) if close > 0 else None,
        "daily_atr_pct": round(atr / close, 4) if close > 0 else None,
        "previous_daily_close": previous_close,
    }


def _intraday_context(intraday_df: pd.DataFrame, previous_daily_close: float | None) -> dict:
    if intraday_df.empty or len(intraday_df) < 5:
        return _empty_intraday_context()

    df = intraday_df.sort_values("Date").copy()
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    cumulative_volume = df["Volume"].replace(0, np.nan).cumsum()
    df["intraday_vwap"] = (typical_price * df["Volume"]).cumsum() / cumulative_volume
    df["intraday_return"] = df["Close"].pct_change()
    df["intraday_atr_14"] = (df["High"] - df["Low"]).rolling(14).mean()
    df["intraday_volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean().replace(0, np.nan)

    latest = df.iloc[-1]
    first = df.iloc[0]
    close = _safe_float(latest["Close"], 0)
    open_price = _safe_float(first["Open"], close)
    vwap = _safe_float(latest.get("intraday_vwap"), close)
    volume_ratio = _safe_float(latest.get("intraday_volume_ratio"), 1)
    atr = _safe_float(latest.get("intraday_atr_14"), 0)
    range_pct = float((df["High"].max() - df["Low"].min()) / close) if close > 0 else 0
    day_return = (close / open_price - 1) if open_price > 0 else 0
    vwap_gap = (close - vwap) / vwap if vwap > 0 else 0
    gap_from_previous_close = (open_price / previous_daily_close - 1) if previous_daily_close else 0

    momentum_score = 50
    momentum_score += 20 if day_return > 0 else -15
    momentum_score += 15 if vwap_gap > 0 else -10
    momentum_score += 10 if volume_ratio > 1.2 else -5 if volume_ratio < 0.8 else 0
    momentum_score = max(0, min(100, momentum_score))

    return {
        "intraday_close": round(close, 2),
        "intraday_open": round(open_price, 2),
        "intraday_return": round(day_return, 4),
        "intraday_range_pct": round(range_pct, 4),
        "intraday_volume_ratio": round(volume_ratio, 4),
        "intraday_vwap": round(vwap, 2),
        "intraday_vwap_gap": round(vwap_gap, 4),
        "intraday_above_vwap": int(close > vwap),
        "intraday_atr_14": round(atr, 4),
        "intraday_gap_from_prev_close": round(gap_from_previous_close, 4),
        "intraday_momentum_score": round(momentum_score, 2),
    }


def _empty_intraday_context() -> dict:
    return {
        "intraday_close": None,
        "intraday_open": None,
        "intraday_return": None,
        "intraday_range_pct": None,
        "intraday_volume_ratio": None,
        "intraday_vwap": None,
        "intraday_vwap_gap": None,
        "intraday_above_vwap": 0,
        "intraday_atr_14": None,
        "intraday_gap_from_prev_close": None,
        "intraday_momentum_score": 50.0,
    }


def _safe_float(value, default: float) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default
