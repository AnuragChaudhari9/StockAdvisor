from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from data.market_data import MarketDataClient


PAPER_TRADES_PATH = Path("backtesting/paper_trades.csv")


class RecommendationPerformanceTester:
    """Tracks paper recommendations and evaluates them after a holding period."""

    columns = [
        "trade_id",
        "ticker",
        "recommendation_date",
        "holding_days",
        "decision",
        "entry_price",
        "final_score",
        "ml_probability",
        "opportunity_score",
        "capital_allocated",
        "status",
        "exit_date",
        "exit_price",
        "actual_return",
        "profit_loss",
        "outcome",
    ]

    def __init__(self, storage_path: Path = PAPER_TRADES_PATH) -> None:
        self.storage_path = storage_path
        self.market_client = MarketDataClient()

    def load_trades(self) -> pd.DataFrame:
        """Load saved paper trades."""
        if not self.storage_path.exists():
            return pd.DataFrame(columns=self.columns)
        trades = pd.read_csv(self.storage_path)
        return trades.reindex(columns=self.columns)

    def create_paper_trades(
        self,
        recommendations: pd.DataFrame,
        selected_tickers: list[str],
        holding_days: int,
        capital_allocated: float,
    ) -> pd.DataFrame:
        """Save selected recommendations as open paper trades."""
        if recommendations.empty or not selected_tickers:
            return self.load_trades()

        existing = self.load_trades()
        today = date.today().isoformat()
        rows = []
        selected = recommendations[recommendations["ticker"].isin(selected_tickers)]

        for _, row in selected.iterrows():
            trade_id = f"{today}-{row['ticker']}-{holding_days}"
            duplicate = existing[
                (existing["trade_id"] == trade_id)
                & (existing["status"].astype(str).str.lower() == "open")
            ]
            if not duplicate.empty:
                continue

            rows.append(
                {
                    "trade_id": trade_id,
                    "ticker": row.get("ticker"),
                    "recommendation_date": today,
                    "holding_days": int(holding_days),
                    "decision": row.get("decision"),
                    "entry_price": float(row.get("entry_price", row.get("close", 0)) or 0),
                    "final_score": float(row.get("final_score", 0) or 0),
                    "ml_probability": float(row.get("ml_probability", 0.5) or 0.5),
                    "opportunity_score": float(row.get("opportunity_score", 0) or 0),
                    "capital_allocated": float(capital_allocated),
                    "status": "open",
                    "exit_date": "",
                    "exit_price": "",
                    "actual_return": "",
                    "profit_loss": "",
                    "outcome": "",
                }
            )

        if rows:
            updated = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
            self._save(updated)
            return updated
        return existing

    def evaluate_open_trades(self) -> pd.DataFrame:
        """Close open paper trades when enough future candles are available."""
        trades = self.load_trades()
        if trades.empty:
            return trades

        open_mask = trades["status"].astype(str).str.lower() == "open"
        for index, trade in trades[open_mask].iterrows():
            ticker = str(trade["ticker"])
            holding_days = int(float(trade["holding_days"]))
            recommendation_date = pd.to_datetime(trade["recommendation_date"])

            history = self.market_client.fetch_stock_history(ticker, period="1y", interval="1d")
            if history.empty:
                continue

            future_rows = history[history["Date"] > recommendation_date].sort_values("Date")
            if len(future_rows) < holding_days:
                continue

            exit_row = future_rows.iloc[holding_days - 1]
            entry_price = float(trade["entry_price"])
            exit_price = float(exit_row["Close"])
            actual_return = (exit_price / entry_price) - 1 if entry_price > 0 else 0.0
            profit_loss = float(trade["capital_allocated"]) * actual_return

            trades.loc[index, "status"] = "closed"
            trades.loc[index, "exit_date"] = pd.to_datetime(exit_row["Date"]).date().isoformat()
            trades.loc[index, "exit_price"] = round(exit_price, 2)
            trades.loc[index, "actual_return"] = round(actual_return, 4)
            trades.loc[index, "profit_loss"] = round(profit_loss, 2)
            trades.loc[index, "outcome"] = "win" if actual_return > 0 else "loss"

        self._save(trades)
        return trades

    def summarize(self, trades: pd.DataFrame | None = None) -> dict:
        """Summarize closed paper-test reliability."""
        trades = self.load_trades() if trades is None else trades
        if trades.empty:
            return {
                "closed_tests": 0,
                "open_tests": 0,
                "win_rate": 0.0,
                "average_return": 0.0,
                "total_profit_loss": 0.0,
            }

        open_tests = int((trades["status"].astype(str).str.lower() == "open").sum())
        closed = trades[trades["status"].astype(str).str.lower() == "closed"].copy()
        if closed.empty:
            return {
                "closed_tests": 0,
                "open_tests": open_tests,
                "win_rate": 0.0,
                "average_return": 0.0,
                "total_profit_loss": 0.0,
            }

        closed["actual_return"] = pd.to_numeric(closed["actual_return"], errors="coerce").fillna(0)
        closed["profit_loss"] = pd.to_numeric(closed["profit_loss"], errors="coerce").fillna(0)
        return {
            "closed_tests": int(len(closed)),
            "open_tests": open_tests,
            "win_rate": round(float((closed["actual_return"] > 0).mean()), 3),
            "average_return": round(float(closed["actual_return"].mean()), 4),
            "total_profit_loss": round(float(closed["profit_loss"].sum()), 2),
        }

    def reliability_by_decision(self, trades: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return reliability metrics grouped by recommendation label."""
        trades = self.load_trades() if trades is None else trades
        if trades.empty:
            return pd.DataFrame()

        closed = trades[trades["status"].astype(str).str.lower() == "closed"].copy()
        if closed.empty:
            return pd.DataFrame()

        closed["actual_return"] = pd.to_numeric(closed["actual_return"], errors="coerce").fillna(0)
        grouped = closed.groupby("decision").agg(
            tests=("trade_id", "count"),
            win_rate=("actual_return", lambda values: round(float((values > 0).mean()), 3)),
            average_return=("actual_return", lambda values: round(float(values.mean()), 4)),
        )
        return grouped.reset_index().sort_values("win_rate", ascending=False)

    def reliability_by_ticker(self, trades: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return reliability metrics grouped by ticker."""
        trades = self.load_trades() if trades is None else trades
        if trades.empty:
            return pd.DataFrame(columns=["ticker", "tests", "win_rate", "average_return"])

        closed = trades[trades["status"].astype(str).str.lower() == "closed"].copy()
        if closed.empty:
            return pd.DataFrame(columns=["ticker", "tests", "win_rate", "average_return"])

        closed["actual_return"] = pd.to_numeric(closed["actual_return"], errors="coerce").fillna(0)
        grouped = closed.groupby("ticker").agg(
            tests=("trade_id", "count"),
            win_rate=("actual_return", lambda values: round(float((values > 0).mean()), 3)),
            average_return=("actual_return", lambda values: round(float(values.mean()), 4)),
        )
        return grouped.reset_index()

    def _save(self, trades: pd.DataFrame) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        trades.reindex(columns=self.columns).to_csv(self.storage_path, index=False)
