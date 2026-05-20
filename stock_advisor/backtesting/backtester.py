from __future__ import annotations

import pandas as pd

from ml.predict_model import ModelPredictor


class Backtester:
    """Runs a simple 10-trading-day hold backtest from model probabilities."""

    def __init__(self, predictor: ModelPredictor | None = None) -> None:
        self.predictor = predictor or ModelPredictor()

    def run(self, feature_dataset: pd.DataFrame, threshold: float = 0.6) -> dict:
        """Simulate buying when model probability exceeds threshold."""
        if feature_dataset.empty or "future_return_10d" not in feature_dataset.columns:
            return {"total_trades": 0, "win_rate": 0.0, "average_return": 0.0}

        predictions = self.predictor.predict(feature_dataset)
        test_df = feature_dataset.reset_index(drop=True).copy()
        test_df["ml_probability"] = predictions["ml_probability"].values
        trades = test_df[test_df["ml_probability"] > threshold]
        if trades.empty:
            return {"total_trades": 0, "win_rate": 0.0, "average_return": 0.0}

        win_rate = float((trades["future_return_10d"] > 0).mean())
        average_return = float(trades["future_return_10d"].mean())
        return {
            "total_trades": int(len(trades)),
            "win_rate": round(win_rate, 3),
            "average_return": round(average_return, 4),
        }
