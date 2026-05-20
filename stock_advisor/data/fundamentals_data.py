from __future__ import annotations

import yfinance as yf


class FundamentalsDataClient:
    """Fetches basic stock fundamentals from yfinance."""

    def fetch_basic_fundamentals(self, ticker: str) -> dict:
        """Return selected fundamental fields when available."""
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}

        keys = ["marketCap", "trailingPE", "forwardPE", "beta", "sector", "industry"]
        return {key: info.get(key) for key in keys}
