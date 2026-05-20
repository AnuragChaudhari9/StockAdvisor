from __future__ import annotations

import numpy as np
import pandas as pd

from config import DEFAULT_INTERVAL, DEFAULT_PERIOD, NIFTY_50_TICKERS
from advisor.mode_strategy_engine import ModeStrategyEngine
from data.intraday_data import IntradayDataClient
from data.market_data import MarketDataClient
from data.news_data import NewsDataClient
from features.feature_builder import build_latest_feature_row
from features.multi_timeframe_features import add_multi_timeframe_features


class OpportunityScanner:
    """Scans the configured stock universe and ranks broad opportunities."""

    def __init__(
        self,
        tickers: list[str] | None = None,
        period: str = DEFAULT_PERIOD,
        interval: str = DEFAULT_INTERVAL,
        include_news: bool = True,
        mode: str = "short_term",
        preloaded_research: dict[str, dict] | None = None,
        shortlist_metadata: pd.DataFrame | None = None,
    ) -> None:
        self.tickers = tickers or NIFTY_50_TICKERS
        self.period = period
        self.interval = interval
        self.include_news = include_news
        self.mode = mode
        self.preloaded_research = preloaded_research or {}
        self.shortlist_metadata = shortlist_metadata
        self.market_client = MarketDataClient()
        self.intraday_client = IntradayDataClient()
        self.news_client = NewsDataClient()
        self.mode_strategy = ModeStrategyEngine()

    def scan(self, top_n: int = 10) -> pd.DataFrame:
        """Return top N ranked opportunities."""
        rows = []
        for ticker in self.tickers:
            if self.mode == "intraday":
                daily_df, intraday_df = self.intraday_client.fetch_daily_and_intraday(
                    ticker,
                    daily_period="1y",
                    intraday_period=self.period,
                    intraday_interval=self.interval,
                )
                price_df = daily_df
            else:
                price_df = self.market_client.fetch_stock_history(ticker, self.period, self.interval)
                daily_df = price_df
                intraday_df = pd.DataFrame()

            if price_df.empty:
                continue

            research = self.preloaded_research.get(ticker, {})
            company_name = str(research.get("company") or ticker.replace(".NS", "").replace("-", " "))
            if research.get("news_items") is not None:
                news_items = research.get("news_items", [])
            else:
                news_items = self.news_client.fetch_company_news(company_name) if self.include_news else []
            row = build_latest_feature_row(ticker, price_df, news_items=news_items)
            if row.empty:
                continue

            row = add_multi_timeframe_features(row, daily_df=daily_df, intraday_df=intraday_df)
            row = self.mode_strategy.add_strategy_context(row, self.mode)
            row["company"] = company_name
            row["news_titles"] = research.get("news_titles") or "\n".join(str(item.get("title", "")) for item in news_items)
            row["news_sources"] = ", ".join(str(item.get("source", "")) for item in news_items if item.get("source"))
            row["research_score"] = research.get("research_score")
            row["research_summary"] = research.get("research_summary")
            scored = self._add_opportunity_score(row)
            rows.append(scored)

        if not rows:
            return pd.DataFrame()

        result = pd.concat(rows, ignore_index=True)
        if self.shortlist_metadata is not None and not self.shortlist_metadata.empty:
            metadata_columns = [
                column
                for column in ["ticker", "shortlist_rank", "shortlist_reason", "shortlist_source"]
                if column in self.shortlist_metadata.columns
            ]
            metadata = self.shortlist_metadata[metadata_columns].copy()
            result = result.merge(metadata, on="ticker", how="left", suffixes=("", "_shortlist"))
        result = result.sort_values("opportunity_score", ascending=False)
        return result.head(top_n).reset_index(drop=True)

    def _add_opportunity_score(self, row: pd.DataFrame) -> pd.DataFrame:
        result = row.copy()
        latest = result.iloc[0]
        volume_ratio = float(latest.get("volume_ratio", 0) or 0)
        return_5d = float(latest.get("return_5d", 0) or 0)
        ema_20_gap = float(latest.get("ema_20_gap", 0) or 0)
        ema_50_gap = float(latest.get("ema_50_gap", 0) or 0)
        rsi = float(latest.get("rsi_14", 50) or 50)
        atr = float(latest.get("atr_14", 0) or 0)
        close = float(latest.get("Close", 0) or 0)
        news = float(latest.get("news_sentiment_score", 0) or 0)
        mode_suitability = float(latest.get("mode_suitability_score", 50) or 50)

        volume_score = min(volume_ratio / 2.0, 1.0)
        trend_score = np.mean([ema_20_gap > 0, ema_50_gap > 0]).item()
        if self.mode == "intraday":
            momentum_score = min(max((return_5d + 0.01) / 0.03, 0), 1)
        elif self.mode == "mid_term":
            momentum_score = min(max((return_5d + 0.05) / 0.15, 0), 1)
        else:
            momentum_score = min(max((return_5d + 0.03) / 0.08, 0), 1)
        volatility_pct = atr / close if close > 0 else 0
        volatility_score = 1 - min(max((volatility_pct - 0.01) / 0.05, 0), 1)
        rsi_score = 1.0 if 45 <= rsi <= 70 else 0.5 if 35 <= rsi < 45 or 70 < rsi <= 80 else 0.2
        news_score = (news + 1) / 2

        opportunity_score = (
            0.20 * volume_score
            + 0.25 * trend_score
            + 0.20 * momentum_score
            + 0.15 * volatility_score
            + 0.10 * rsi_score
            + 0.10 * news_score
        )
        result["volume_score"] = volume_score
        result["trend_score"] = trend_score
        result["momentum_score"] = momentum_score
        result["volatility_score"] = volatility_score
        result["news_score"] = news_score
        blended_score = 0.75 * float(opportunity_score * 100) + 0.25 * mode_suitability
        result["opportunity_score"] = round(blended_score, 2)
        result["scan_mode"] = self.mode
        return result
