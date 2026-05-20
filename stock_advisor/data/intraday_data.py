from __future__ import annotations

import pandas as pd

from data.market_data import MarketDataClient


class IntradayDataClient:
    """Fetches daily context plus intraday timing data for short-horizon decisions."""

    def __init__(self) -> None:
        self.market_client = MarketDataClient()

    def fetch_daily_and_intraday(
        self,
        ticker: str,
        daily_period: str = "1y",
        intraday_period: str = "5d",
        intraday_interval: str = "15m",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return daily history and true intraday candles when available."""
        daily_df = self.market_client.fetch_stock_history(
            ticker,
            period=daily_period,
            interval="1d",
            fallback_to_daily=False,
        )
        intraday_df = self.market_client.fetch_stock_history(
            ticker,
            period=intraday_period,
            interval=intraday_interval,
            fallback_to_daily=False,
        )
        return daily_df, intraday_df
