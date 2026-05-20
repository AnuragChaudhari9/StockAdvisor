from __future__ import annotations

import contextlib
import io
import logging

import pandas as pd
import yfinance as yf


logging.getLogger("yfinance").setLevel(logging.CRITICAL)


class MarketDataClient:
    """Fetches market data from Yahoo Finance through yfinance."""

    def fetch_stock_history(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        fallback_to_daily: bool = True,
    ) -> pd.DataFrame:
        """Fetch OHLCV history for one ticker."""
        raw = self._download(ticker, period, interval)
        if fallback_to_daily and (raw is None or raw.empty) and interval != "1d":
            raw = self._download(ticker, period="6mo", interval="1d")

        if raw is None or raw.empty:
            return self._empty_frame()

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = raw.reset_index()
        if "Date" not in df.columns and "Datetime" in df.columns:
            df = df.rename(columns={"Datetime": "Date"})

        required = ["Date", "Open", "High", "Low", "Close", "Volume"]
        missing = [col for col in required if col not in df.columns]
        if missing:
            return self._empty_frame()

        df = df[required].copy()
        df["Ticker"] = ticker
        df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
        df["Date"] = pd.to_datetime(df["Date"])
        numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        return df.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)

    def _download(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        """Download data while suppressing noisy yfinance warnings for failed tickers."""
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return yf.download(
                    ticker,
                    period=period,
                    interval=interval,
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                )
        except Exception:
            return pd.DataFrame()

    def fetch_multiple_stocks(
        self, tickers: list[str], period: str = "1y", interval: str = "1d"
    ) -> pd.DataFrame:
        """Fetch OHLCV history for multiple tickers."""
        frames = [self.fetch_stock_history(ticker, period, interval) for ticker in tickers]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return self._empty_frame()
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _empty_frame() -> pd.DataFrame:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume", "Ticker"])
