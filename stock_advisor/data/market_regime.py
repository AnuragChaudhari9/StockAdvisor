from __future__ import annotations

import pandas as pd

from config import BENCHMARK_TICKER, MODE_SETTINGS
from data.market_data import MarketDataClient
from features.technical_features import build_technical_features


class MarketRegimeAnalyzer:
    """Analyzes broad Nifty market context before stock selection."""

    def __init__(self, benchmark_ticker: str = BENCHMARK_TICKER) -> None:
        self.benchmark_ticker = benchmark_ticker
        self.market_client = MarketDataClient()

    def analyze(self, mode: str = "short_term") -> dict:
        """Return a compact market regime summary."""
        settings = MODE_SETTINGS.get(mode, MODE_SETTINGS["short_term"])
        period = settings["period"]
        interval = settings["interval"]
        df = self.market_client.fetch_stock_history(self.benchmark_ticker, period=period, interval=interval)
        if df.empty:
            return self._fallback("Benchmark data unavailable.")

        features = build_technical_features(df).dropna(subset=["Close", "ema_20", "ema_50", "rsi_14"])
        if features.empty:
            return self._fallback("Benchmark features unavailable.")

        latest = features.iloc[-1]
        close = float(latest["Close"])
        ema_20_gap = float(latest.get("ema_20_gap", 0) or 0)
        ema_50_gap = float(latest.get("ema_50_gap", 0) or 0)
        rsi = float(latest.get("rsi_14", 50) or 50)
        return_5 = float(latest.get("return_5d", 0) or 0)
        return_10 = float(latest.get("return_10d", 0) or 0)

        trend_points = 0
        trend_points += 1 if ema_20_gap > 0 else 0
        trend_points += 1 if ema_50_gap > 0 else 0
        trend_points += 1 if return_5 > 0 else 0
        trend_points += 1 if return_10 > 0 else 0
        trend_points += 1 if 45 <= rsi <= 70 else 0
        regime_score = round((trend_points / 5) * 100, 2)

        if regime_score >= 70:
            regime = "Supportive"
            allocation_multiplier = 1.0
        elif regime_score >= 45:
            regime = "Neutral"
            allocation_multiplier = 0.75
        else:
            regime = "Risk-Off"
            allocation_multiplier = 0.5

        return {
            "benchmark": self.benchmark_ticker,
            "mode": mode,
            "regime": regime,
            "regime_score": regime_score,
            "allocation_multiplier": allocation_multiplier,
            "close": round(close, 2),
            "ema_20_gap": round(ema_20_gap, 4),
            "ema_50_gap": round(ema_50_gap, 4),
            "rsi_14": round(rsi, 2),
            "return_5d": round(return_5, 4),
            "return_10d": round(return_10, 4),
            "notes": self._notes(regime, ema_20_gap, ema_50_gap, rsi),
        }

    @staticmethod
    def _notes(regime: str, ema_20_gap: float, ema_50_gap: float, rsi: float) -> str:
        notes = [f"Nifty regime is {regime.lower()}."]
        if ema_20_gap > 0 and ema_50_gap > 0:
            notes.append("Benchmark is above both 20 EMA and 50 EMA.")
        else:
            notes.append("Benchmark is below or mixed against key EMAs.")
        if rsi > 75:
            notes.append("RSI is stretched, so chasing entries is risky.")
        elif rsi < 40:
            notes.append("RSI is weak, so position size should be conservative.")
        return " ".join(notes)

    @staticmethod
    def _fallback(reason: str) -> dict:
        return {
            "benchmark": BENCHMARK_TICKER,
            "mode": "unknown",
            "regime": "Unknown",
            "regime_score": 50.0,
            "allocation_multiplier": 0.75,
            "close": None,
            "ema_20_gap": None,
            "ema_50_gap": None,
            "rsi_14": None,
            "return_5d": None,
            "return_10d": None,
            "notes": reason,
        }
