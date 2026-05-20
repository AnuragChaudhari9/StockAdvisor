from __future__ import annotations

import pandas as pd

from data.sector_data import get_sector_for_ticker
from features.candlestick_features import add_candlestick_features
from features.news_features import score_news_items
from features.technical_features import build_technical_features


def build_latest_feature_row(
    ticker: str,
    price_df: pd.DataFrame,
    news_items: list[dict] | None = None,
    fundamentals: dict | None = None,
) -> pd.DataFrame:
    """Build one latest feature row for prediction and scoring."""
    if price_df.empty:
        return pd.DataFrame()

    features = build_technical_features(price_df)
    features = add_candlestick_features(features)
    features = features.dropna(subset=["Close", "ema_20", "ema_50", "atr_14", "volume_ratio"])
    if features.empty:
        return pd.DataFrame()

    latest = features.tail(1).copy()
    latest["ticker"] = ticker
    latest["close"] = latest["Close"]
    latest["sector"] = get_sector_for_ticker(ticker)

    news_score = score_news_items(news_items)
    latest["news_sentiment_score"] = news_score["news_sentiment_score"]
    latest["news_count"] = news_score["news_count"]

    fundamentals = fundamentals or {}
    latest["marketCap"] = fundamentals.get("marketCap")
    latest["trailingPE"] = fundamentals.get("trailingPE")
    latest["forwardPE"] = fundamentals.get("forwardPE")
    latest["beta"] = fundamentals.get("beta")
    latest["fundamental_sector"] = fundamentals.get("sector")
    latest["industry"] = fundamentals.get("industry")
    return latest.reset_index(drop=True)
