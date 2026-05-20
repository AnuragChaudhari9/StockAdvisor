from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from data.news_data import NewsDataClient
from data.sector_data import get_sector_for_ticker
from features.news_features import NEGATIVE_WORDS, POSITIVE_WORDS, score_news_items


class ResearchCollector:
    """Collects lightweight research context before structured market-data pulls."""

    def __init__(self) -> None:
        self.news_client = NewsDataClient()

    def collect_for_universe(self, tickers: list[str], max_news_items: int = 3) -> tuple[pd.DataFrame, list[dict]]:
        """Collect news and sector context for an allowed ticker universe."""
        rows = []
        max_workers = min(12, max(1, len(tickers)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._collect_one, ticker, max_news_items): ticker
                for ticker in tickers
            }
            for future in as_completed(futures):
                rows.append(future.result())

        market_news = self.news_client.fetch_company_news("Nifty 50 market India", max_items=5)
        research = pd.DataFrame(rows)
        if not research.empty:
            research["ticker_order"] = research["ticker"].apply(lambda ticker: tickers.index(ticker) if ticker in tickers else 999)
            research = research.sort_values("ticker_order").drop(columns=["ticker_order"]).reset_index(drop=True)
        return research, market_news

    def _collect_one(self, ticker: str, max_news_items: int) -> dict:
        company = self.company_name_from_ticker(ticker)
        news_items = self.news_client.fetch_company_news(company, max_items=max_news_items)
        news_score = score_news_items(news_items)
        titles = [str(item.get("title", "")) for item in news_items]
        positive_terms = self._matching_terms(titles, POSITIVE_WORDS)
        negative_terms = self._matching_terms(titles, NEGATIVE_WORDS)
        sentiment = float(news_score["news_sentiment_score"])
        research_score = self._research_score(sentiment, len(titles), positive_terms, negative_terms)
        return {
            "ticker": ticker,
            "company": company,
            "sector": get_sector_for_ticker(ticker),
            "news_items": news_items,
            "news_titles": "\n".join(titles),
            "news_count": news_score["news_count"],
            "news_sentiment_score": sentiment,
            "positive_terms": ", ".join(positive_terms),
            "negative_terms": ", ".join(negative_terms),
            "research_score": research_score,
            "research_summary": self._summary(ticker, sentiment, positive_terms, negative_terms),
        }

    @staticmethod
    def to_preloaded_research(research_df: pd.DataFrame) -> dict[str, dict]:
        """Create a ticker-keyed lookup for later scanner reuse."""
        if research_df.empty:
            return {}
        return {str(row["ticker"]): row.to_dict() for _, row in research_df.iterrows()}

    @staticmethod
    def company_name_from_ticker(ticker: str) -> str:
        return ticker.replace(".NS", "").replace("-", " ")

    @staticmethod
    def _matching_terms(titles: list[str], words: set[str]) -> list[str]:
        text = " ".join(titles).lower()
        return sorted(word for word in words if word in text)

    @staticmethod
    def _research_score(sentiment: float, news_count: int, positive_terms: list[str], negative_terms: list[str]) -> float:
        score = 50 + sentiment * 25
        score += min(news_count, 3) * 2
        score += min(len(positive_terms), 4) * 3
        score -= min(len(negative_terms), 4) * 4
        return round(max(0, min(100, score)), 2)

    @staticmethod
    def _summary(ticker: str, sentiment: float, positive_terms: list[str], negative_terms: list[str]) -> str:
        if sentiment > 0:
            direction = "positive"
        elif sentiment < 0:
            direction = "negative"
        else:
            direction = "mixed or neutral"
        positives = ", ".join(positive_terms) if positive_terms else "no major positive keywords"
        negatives = ", ".join(negative_terms) if negative_terms else "no major negative keywords"
        return f"{ticker} has {direction} news context; positives: {positives}; risks: {negatives}."
