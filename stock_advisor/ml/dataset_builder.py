from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DEFAULT_INTERVAL, NIFTY_50_TICKERS
from data.market_data import MarketDataClient
from features.candlestick_features import add_candlestick_features
from features.technical_features import build_technical_features


DATASET_PATH = Path("ml/model_store/training_dataset.csv")


def build_dataset(tickers: list[str] | None = None, period: str = "5y", output_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Build and save a supervised historical dataset."""
    tickers = tickers or NIFTY_50_TICKERS
    client = MarketDataClient()
    frames = []

    for ticker in tickers:
        price_df = client.fetch_stock_history(ticker, period=period, interval=DEFAULT_INTERVAL)
        if price_df.empty:
            continue

        features = build_technical_features(price_df)
        features = add_candlestick_features(features)
        features["future_return_10d"] = features["Close"].shift(-10) / features["Close"] - 1
        features["target"] = (features["future_return_10d"] > 0.03).astype(int)
        features["ticker"] = ticker
        frames.append(features)

    if not frames:
        return pd.DataFrame()

    dataset = pd.concat(frames, ignore_index=True)
    dataset = dataset.dropna(subset=["future_return_10d", "target"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    return dataset


if __name__ == "__main__":
    built = build_dataset()
    print(f"Saved dataset with {len(built)} rows to {DATASET_PATH}")
