from __future__ import annotations

import pandas as pd


class ModeStrategyEngine:
    """Adds mode-specific suitability and timing guidance before final scoring."""

    def add_strategy_context(self, row: pd.DataFrame, mode: str) -> pd.DataFrame:
        """Attach strategy fields for intraday, short-term, or mid-term decisions."""
        if row.empty:
            return row

        result = row.copy()
        latest = result.iloc[0]
        if mode == "intraday":
            strategy = self._intraday_strategy(latest)
        elif mode == "mid_term":
            strategy = self._mid_term_strategy(latest)
        else:
            strategy = self._short_term_strategy(latest)

        for key, value in strategy.items():
            result[key] = value
        return result

    def _intraday_strategy(self, row: pd.Series) -> dict:
        daily_trend = self._safe_float(row.get("daily_trend_score"), 50)
        intraday_momentum = self._safe_float(row.get("intraday_momentum_score"), 50)
        volume_ratio = self._safe_float(row.get("intraday_volume_ratio", row.get("volume_ratio", 1)), 1)
        above_vwap = int(row.get("intraday_above_vwap", 0) or 0)
        gap = abs(self._safe_float(row.get("intraday_gap_from_prev_close"), 0))

        score = 0.40 * daily_trend + 0.35 * intraday_momentum + 15 * above_vwap
        score += 10 if volume_ratio >= 1.2 else -5 if volume_ratio < 0.8 else 0
        score -= 10 if gap > 0.025 else 0
        score = max(0, min(100, score))

        if score >= 70:
            bias = "Intraday Long Setup"
            timing = "Price timing is favorable if it holds above VWAP with volume."
        elif score >= 50:
            bias = "Intraday Watch"
            timing = "Wait for VWAP reclaim or volume confirmation before acting."
        else:
            bias = "Intraday Avoid"
            timing = "Intraday timing is weak; avoid forcing a trade."

        return {
            "mode_suitability_score": round(score, 2),
            "mode_bias": bias,
            "setup_quality": self._quality(score),
            "timing_signal": timing,
            "entry_reference": self._entry_reference(row, mode="intraday"),
            "time_stop": "Exit by 15:10 IST or earlier if stop loss hits.",
            "strategy_notes": "Daily context is used for bias; intraday VWAP, volume, and momentum are used for timing.",
        }

    def _short_term_strategy(self, row: pd.Series) -> dict:
        daily_trend = self._safe_float(row.get("daily_trend_score"), 50)
        rsi = self._safe_float(row.get("rsi_14"), 50)
        volume_ratio = self._safe_float(row.get("volume_ratio"), 1)
        score = 0.60 * daily_trend + 20 * (45 <= rsi <= 70) + 10 * min(volume_ratio, 1.5) / 1.5
        score = max(0, min(100, score))
        return {
            "mode_suitability_score": round(score, 2),
            "mode_bias": "Short-Term Momentum" if score >= 60 else "Short-Term Watch",
            "setup_quality": self._quality(score),
            "timing_signal": "Prefer close above 20 EMA and healthy volume confirmation.",
            "entry_reference": self._entry_reference(row, mode="short_term"),
            "time_stop": "Review after 5 to 15 trading days or earlier if thesis breaks.",
            "strategy_notes": "Short-term mode emphasizes daily trend, RSI health, and volume confirmation.",
        }

    def _mid_term_strategy(self, row: pd.Series) -> dict:
        daily_trend = self._safe_float(row.get("daily_trend_score"), 50)
        ema_50_gap = self._safe_float(row.get("ema_50_gap"), 0)
        rsi = self._safe_float(row.get("rsi_14"), 50)
        score = 0.70 * daily_trend + 15 * (ema_50_gap > 0) + 15 * (40 <= rsi <= 68)
        score = max(0, min(100, score))
        return {
            "mode_suitability_score": round(score, 2),
            "mode_bias": "Mid-Term Accumulation" if score >= 65 else "Mid-Term Watch",
            "setup_quality": self._quality(score),
            "timing_signal": "Prefer staged entries near support or after weekly strength confirmation.",
            "entry_reference": self._entry_reference(row, mode="mid_term"),
            "time_stop": "Review weekly; reassess after 4 to 12 weeks or if trend breaks.",
            "strategy_notes": "Mid-term mode emphasizes sustained daily trend and avoiding overextended entries.",
        }

    @staticmethod
    def _quality(score: float) -> str:
        if score >= 75:
            return "High"
        if score >= 55:
            return "Medium"
        return "Low"

    @staticmethod
    def _entry_reference(row: pd.Series, mode: str) -> str:
        close = row.get("close", row.get("Close", 0))
        vwap = row.get("intraday_vwap")
        support = row.get("daily_support_20d")
        ema_20_gap = row.get("ema_20_gap", 0)

        if mode == "intraday" and pd.notna(vwap):
            return f"Use VWAP around {float(vwap):.2f} and current price around {float(close):.2f} as timing references."
        if mode == "mid_term" and pd.notna(support):
            return f"Use 20-day support near {float(support):.2f} and current price around {float(close):.2f} for staged entry planning."
        if ema_20_gap and ema_20_gap > 0:
            return f"Current price around {float(close):.2f}; avoid chasing far above the 20 EMA."
        return f"Current price around {float(close):.2f}; wait for confirmation above key moving averages."

    @staticmethod
    def _safe_float(value, default: float) -> float:
        try:
            if pd.isna(value):
                return default
            return float(value)
        except (TypeError, ValueError):
            return default
