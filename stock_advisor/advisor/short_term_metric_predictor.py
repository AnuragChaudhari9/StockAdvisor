from __future__ import annotations

import pandas as pd


class ShortTermMetricPredictor:
    """Creates a direct short-term probability from calculated market features."""

    def predict(self, feature_rows: pd.DataFrame) -> pd.DataFrame:
        """Return ticker-level probabilities for short-term mode."""
        if feature_rows.empty:
            return pd.DataFrame(columns=["ticker", "metric_probability", "metric_prediction_reason"])

        rows = []
        for _, row in feature_rows.iterrows():
            probability, reason = self._score_row(row)
            rows.append(
                {
                    "ticker": row.get("ticker"),
                    "metric_probability": probability,
                    "metric_prediction_reason": reason,
                }
            )
        return pd.DataFrame(rows)

    def _score_row(self, row: pd.Series) -> tuple[float, str]:
        ema_20_gap = self._safe_float(row.get("ema_20_gap"), 0)
        ema_50_gap = self._safe_float(row.get("ema_50_gap"), 0)
        return_5d = self._safe_float(row.get("return_5d"), 0)
        return_10d = self._safe_float(row.get("return_10d"), 0)
        rsi = self._safe_float(row.get("rsi_14"), 50)
        volume_ratio = self._safe_float(row.get("volume_ratio"), 1)
        daily_atr_pct = self._safe_float(row.get("daily_atr_pct"), 0.025)
        mode_suitability = self._safe_float(row.get("mode_suitability_score"), 50)

        trend_score = 0
        trend_score += 35 if ema_20_gap > 0 else 10
        trend_score += 35 if ema_50_gap > 0 else 10
        trend_score += min(max((ema_20_gap + 0.03) / 0.08, 0), 1) * 30

        momentum_score = 50
        momentum_score += min(max(return_5d / 0.04, -1), 1) * 25
        momentum_score += min(max(return_10d / 0.07, -1), 1) * 25
        momentum_score = max(0, min(100, momentum_score))

        if 45 <= rsi <= 68:
            rsi_score = 100
        elif 38 <= rsi < 45 or 68 < rsi <= 75:
            rsi_score = 65
        else:
            rsi_score = 30

        volume_score = min(max(volume_ratio / 1.8, 0), 1) * 100
        volatility_score = 100 - min(max((daily_atr_pct - 0.015) / 0.05, 0), 1) * 60

        raw_score = (
            0.25 * trend_score
            + 0.20 * momentum_score
            + 0.15 * rsi_score
            + 0.15 * volume_score
            + 0.10 * volatility_score
            + 0.15 * mode_suitability
        )
        probability = round(max(0.05, min(0.95, raw_score / 100)), 4)

        reasons = []
        reasons.append("trend positive" if ema_20_gap > 0 and ema_50_gap > 0 else "trend mixed")
        reasons.append("momentum positive" if return_5d > 0 and return_10d > 0 else "momentum mixed")
        reasons.append("RSI healthy" if 45 <= rsi <= 68 else "RSI not ideal")
        reasons.append("volume supportive" if volume_ratio >= 1.1 else "volume not strong")
        return probability, ", ".join(reasons)

    @staticmethod
    def _safe_float(value, default: float) -> float:
        try:
            if pd.isna(value):
                return default
            return float(value)
        except (TypeError, ValueError):
            return default
