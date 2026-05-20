from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from config import GEMINI_API_KEY, GEMINI_MODEL


class GeminiFlashStockAnalyzer:
    """Uses Gemini Flash for news/context analysis before ML and risk scoring."""

    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        model_name: str = GEMINI_MODEL,
        enabled: bool = True,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.enabled = enabled
        self.client = None
        self.warning: str | None = None
        self._load_client()

    def _load_client(self) -> None:
        if not self.enabled:
            self.warning = "Gemini analysis disabled by request."
            return
        if not self.api_key:
            self.warning = "GEMINI_API_KEY is missing. Using neutral Gemini score."
            return
        try:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)
        except Exception as exc:
            self.warning = f"Gemini client could not be loaded: {exc}. Using neutral Gemini score."
            self.client = None

    def analyze_candidates(self, candidates: pd.DataFrame, market_regime: dict, mode: str) -> pd.DataFrame:
        """Analyze candidates with Gemini Flash and return ticker-level LLM scores."""
        if candidates.empty:
            return pd.DataFrame()

        rows = []
        for _, row in candidates.iterrows():
            rows.append(self.analyze_candidate(row, market_regime, mode))
        return pd.DataFrame(rows)

    def analyze_candidate(self, row: pd.Series, market_regime: dict, mode: str) -> dict:
        """Analyze one stock candidate with Gemini Flash."""
        ticker = str(row.get("ticker", ""))
        if self.client is None:
            return self._neutral_result(ticker, self.warning)

        prompt = self._build_prompt(row, market_regime, mode)
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            parsed = self._parse_json(getattr(response, "text", "") or "")
            return self._normalize_result(ticker, parsed)
        except Exception as exc:
            return self._neutral_result(ticker, f"Gemini analysis failed: {exc}")

    def _build_prompt(self, row: pd.Series, market_regime: dict, mode: str) -> str:
        news_titles = str(row.get("news_titles", "") or "No news titles available.")
        return f"""
You are a cautious Indian equity research assistant for personal research.
Analyze only the data provided below. Do not invent news, financials, targets, or broker calls.
This is not financial advice and no order will be placed.

Task:
Give a pre-ML qualitative decision for whether this stock should proceed to ML/risk evaluation.
Focus on news context, likely catalysts, visible risks, technical context, and selected user mode.

Return only valid JSON with these exact keys:
{{
  "llm_action": "Proceed to ML" | "Watch Only" | "Avoid Before ML",
  "llm_pre_score": number from 0 to 100,
  "llm_sentiment_score": number from -1 to 1,
  "llm_confidence": number from 0 to 1,
  "llm_summary": "one short paragraph",
  "llm_catalysts": "comma separated short catalysts",
  "llm_risks": "comma separated short risks"
}}

Mode: {mode}
Ticker: {row.get("ticker")}
Close: {row.get("close", row.get("Close"))}
Opportunity score before ML: {row.get("opportunity_score")}
5 day return: {row.get("return_5d")}
10 day return: {row.get("return_10d")}
RSI 14: {row.get("rsi_14")}
Volume ratio: {row.get("volume_ratio")}
EMA 20 gap: {row.get("ema_20_gap")}
EMA 50 gap: {row.get("ema_50_gap")}
ATR 14: {row.get("atr_14")}
Risk ATR used for sizing: {row.get("risk_atr")}
Daily trend score: {row.get("daily_trend_score")}
Daily 20-day support: {row.get("daily_support_20d")}
Daily 20-day resistance: {row.get("daily_resistance_20d")}
Distance to support: {row.get("distance_to_support")}
Distance to resistance: {row.get("distance_to_resistance")}
Daily ATR percent: {row.get("daily_atr_pct")}
Intraday close: {row.get("intraday_close")}
Intraday return: {row.get("intraday_return")}
Intraday VWAP: {row.get("intraday_vwap")}
Intraday VWAP gap: {row.get("intraday_vwap_gap")}
Intraday volume ratio: {row.get("intraday_volume_ratio")}
Intraday momentum score: {row.get("intraday_momentum_score")}
Intraday gap from previous close: {row.get("intraday_gap_from_prev_close")}
Mode suitability score: {row.get("mode_suitability_score")}
Mode bias: {row.get("mode_bias")}
Setup quality: {row.get("setup_quality")}
Timing signal: {row.get("timing_signal")}
Keyword news sentiment: {row.get("news_sentiment_score")}
Market regime: {market_regime.get("regime")}
Market regime score: {market_regime.get("regime_score")}
Market notes: {market_regime.get("notes")}

Recent news titles:
{news_titles}
""".strip()

    def _parse_json(self, text: str) -> dict[str, Any]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))

    def _normalize_result(self, ticker: str, parsed: dict[str, Any]) -> dict:
        action = str(parsed.get("llm_action", "Watch Only"))
        if action not in {"Proceed to ML", "Watch Only", "Avoid Before ML"}:
            action = "Watch Only"

        return {
            "ticker": ticker,
            "llm_model": self.model_name,
            "llm_action": action,
            "llm_pre_score": self._clip_float(parsed.get("llm_pre_score"), 0, 100, 50),
            "llm_sentiment_score": self._clip_float(parsed.get("llm_sentiment_score"), -1, 1, 0),
            "llm_confidence": self._clip_float(parsed.get("llm_confidence"), 0, 1, 0.5),
            "llm_summary": str(parsed.get("llm_summary", "Gemini returned no summary.")),
            "llm_catalysts": str(parsed.get("llm_catalysts", "")),
            "llm_risks": str(parsed.get("llm_risks", "")),
            "llm_warning": None,
        }

    def _neutral_result(self, ticker: str, warning: str | None) -> dict:
        return {
            "ticker": ticker,
            "llm_model": self.model_name,
            "llm_action": "Watch Only",
            "llm_pre_score": 50.0,
            "llm_sentiment_score": 0.0,
            "llm_confidence": 0.0,
            "llm_summary": "Gemini Flash analysis was not available, so the system used a neutral qualitative score.",
            "llm_catalysts": "",
            "llm_risks": "LLM analysis unavailable",
            "llm_warning": warning,
        }

    @staticmethod
    def _clip_float(value: Any, lower: float, upper: float, default: float) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return default
        return max(lower, min(upper, result))
