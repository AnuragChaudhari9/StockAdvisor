from __future__ import annotations

from typing import Any

import pandas as pd


SHORTLIST_COLUMNS = [
    "ticker",
    "company",
    "shortlist_rank",
    "llm_action",
    "llm_pre_score",
    "llm_sentiment_score",
    "llm_confidence",
    "llm_summary",
    "llm_catalysts",
    "llm_risks",
    "shortlist_reason",
    "shortlist_source",
    "llm_warning",
]


def validate_shortlist_items(items: list[dict[str, Any]], allowed_tickers: set[str], top_n: int) -> pd.DataFrame:
    """Validate and normalize Gemini shortlist JSON."""
    rows = []
    seen = set()
    for item in items:
        ticker = str(item.get("ticker", "")).upper().strip()
        if ticker not in allowed_tickers or ticker in seen:
            continue
        seen.add(ticker)
        rank = int(item.get("rank", len(rows) + 1) or len(rows) + 1)
        score = _clip_float(item.get("priority_score", item.get("llm_pre_score")), 0, 100, 50)
        sentiment = _clip_float(item.get("sentiment_score", item.get("llm_sentiment_score")), -1, 1, 0)
        confidence = _clip_float(item.get("confidence", item.get("llm_confidence")), 0, 1, 0.5)
        rows.append(
            {
                "ticker": ticker,
                "company": str(item.get("company", ticker.replace(".NS", ""))),
                "shortlist_rank": rank,
                "llm_action": str(item.get("action", "Proceed to ML")),
                "llm_pre_score": score,
                "llm_sentiment_score": sentiment,
                "llm_confidence": confidence,
                "llm_summary": str(item.get("summary", item.get("reason", ""))),
                "llm_catalysts": _join_list(item.get("catalysts", "")),
                "llm_risks": _join_list(item.get("risks", "")),
                "shortlist_reason": str(item.get("reason", item.get("summary", ""))),
                "shortlist_source": "gemini_flash_shortlist",
                "llm_warning": None,
            }
        )
        if len(rows) >= top_n:
            break

    return pd.DataFrame(rows, columns=SHORTLIST_COLUMNS)


def fallback_shortlist(research_df: pd.DataFrame, top_n: int, warning: str | None) -> pd.DataFrame:
    """Build a deterministic shortlist when Gemini is unavailable."""
    if research_df.empty:
        return pd.DataFrame(columns=SHORTLIST_COLUMNS)

    ranked = research_df.copy()
    ranked["research_score"] = pd.to_numeric(ranked.get("research_score", 50), errors="coerce").fillna(50)
    ranked = ranked.sort_values("research_score", ascending=False).head(top_n).reset_index(drop=True)
    rows = []
    for index, row in ranked.iterrows():
        score = float(row.get("research_score", 50) or 50)
        sentiment = float(row.get("news_sentiment_score", 0) or 0)
        rows.append(
            {
                "ticker": row.get("ticker"),
                "company": row.get("company"),
                "shortlist_rank": index + 1,
                "llm_action": "Watch Only",
                "llm_pre_score": score,
                "llm_sentiment_score": sentiment,
                "llm_confidence": 0.0,
                "llm_summary": "Gemini shortlist was unavailable, so this stock came from deterministic news and sector research fallback.",
                "llm_catalysts": row.get("positive_terms", ""),
                "llm_risks": row.get("negative_terms", "LLM shortlist unavailable"),
                "shortlist_reason": row.get("research_summary", ""),
                "shortlist_source": "deterministic_research_fallback",
                "llm_warning": warning,
            }
        )
    return pd.DataFrame(rows, columns=SHORTLIST_COLUMNS)


def _clip_float(value: Any, lower: float, upper: float, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return max(lower, min(upper, result))


def _join_list(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)
