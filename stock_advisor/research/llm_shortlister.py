from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from config import GEMINI_API_KEY, GEMINI_MODEL
from research.shortlist_schema import fallback_shortlist, validate_shortlist_items


class GeminiResearchShortlister:
    """Uses Gemini Flash to shortlist stocks from collected market research."""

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
            self.warning = "Gemini research shortlist disabled by request."
            return
        if not self.api_key:
            self.warning = "GEMINI_API_KEY is missing. Using deterministic research fallback shortlist."
            return
        try:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)
        except Exception as exc:
            self.warning = f"Gemini shortlister could not be loaded: {exc}. Using deterministic fallback."

    def shortlist(
        self,
        research_df: pd.DataFrame,
        market_news: list[dict],
        market_regime: dict,
        mode: str,
        top_n: int,
        allowed_tickers: list[str],
    ) -> pd.DataFrame:
        """Return a validated Gemini shortlist dataframe."""
        if research_df.empty:
            return fallback_shortlist(research_df, top_n, "No research rows were collected.")
        if self.client is None:
            return fallback_shortlist(research_df, top_n, self.warning)

        prompt = self._build_prompt(research_df, market_news, market_regime, mode, top_n, allowed_tickers)
        try:
            response = self.client.models.generate_content(model=self.model_name, contents=prompt)
            parsed = self._parse_json(getattr(response, "text", "") or "")
            items = parsed.get("shortlist", [])
            validated = validate_shortlist_items(items, set(allowed_tickers), top_n)
            if validated.empty:
                return fallback_shortlist(research_df, top_n, "Gemini returned no valid allowed tickers.")
            validated["llm_model"] = self.model_name
            return validated
        except Exception as exc:
            return fallback_shortlist(research_df, top_n, f"Gemini shortlist failed: {exc}")

    def _build_prompt(
        self,
        research_df: pd.DataFrame,
        market_news: list[dict],
        market_regime: dict,
        mode: str,
        top_n: int,
        allowed_tickers: list[str],
    ) -> str:
        compact_rows = []
        for _, row in research_df.iterrows():
            compact_rows.append(
                {
                    "ticker": str(row.get("ticker", "")),
                    "company": str(row.get("company", "")),
                    "sector": str(row.get("sector", "")),
                    "news_sentiment_score": self._safe_number(row.get("news_sentiment_score"), 0),
                    "research_score": self._safe_number(row.get("research_score"), 50),
                    "positive_terms": str(row.get("positive_terms", "")),
                    "negative_terms": str(row.get("negative_terms", "")),
                    "news_titles": str(row.get("news_titles", "")).split("\n")[:3],
                }
            )

        market_titles = [str(item.get("title", "")) for item in market_news]
        return f"""
You are an Indian equity research assistant. Create a pre-structured-data shortlist for personal research.
Use only the supplied research context. Do not invent tickers, news, prices, targets, or broker calls.
Allowed tickers: {allowed_tickers}
Mode selected by user: {mode}
Number of companies to shortlist: {top_n}
Market regime: {market_regime}
Market news titles: {market_titles}

Company research context:
{json.dumps(compact_rows, ensure_ascii=True)}

Return only valid JSON:
{{
  "shortlist": [
    {{
      "rank": 1,
      "ticker": "RELIANCE.NS",
      "company": "RELIANCE",
      "action": "Proceed to ML",
      "priority_score": 0,
      "sentiment_score": 0,
      "confidence": 0,
      "reason": "short reason based only on provided context",
      "summary": "one sentence",
      "catalysts": ["catalyst 1"],
      "risks": ["risk 1"]
    }}
  ]
}}

Rules:
- Use only allowed tickers.
- priority_score must be 0 to 100.
- sentiment_score must be -1 to 1.
- confidence must be 0 to 1.
- Prefer companies with clear catalysts, cleaner news, supportive sector/market context, and suitability for the selected mode.
- If news is mixed, lower confidence.
""".strip()

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))

    @staticmethod
    def _safe_number(value, default: float) -> float:
        try:
            if pd.isna(value):
                return default
            return float(value)
        except (TypeError, ValueError):
            return default
