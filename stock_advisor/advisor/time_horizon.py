from __future__ import annotations

from datetime import date

import pandas as pd

from config import MODE_SETTINGS


class TimeHorizonPlanner:
    """Creates mode-specific holding period and review guidance."""

    def plan(self, mode: str, score: float, rsi: float | None = None) -> dict:
        """Return holding period, planned exit date, and entry/exit guidance."""
        settings = MODE_SETTINGS.get(mode, MODE_SETTINGS["short_term"])
        holding_days = int(settings["holding_days"])
        if mode == "short_term" and score >= 80:
            holding_days = 15
        elif mode == "short_term" and score < 60:
            holding_days = 5
        elif mode == "mid_term" and score >= 80:
            holding_days = 60
        elif mode == "mid_term" and score < 60:
            holding_days = 25

        planned_exit_date = self._business_day_after(date.today(), holding_days)
        rsi_note = ""
        if rsi is not None and rsi > 75:
            rsi_note = " RSI is stretched, so use stricter entry confirmation."
        elif rsi is not None and rsi < 40:
            rsi_note = " RSI is weak, so wait for reversal confirmation."

        if mode == "intraday":
            entry_plan = "Consider only after the first 15 to 30 minutes if trend and volume confirm."
            exit_plan = f"Exit before {settings['review_time']} unless stop loss or target is hit first."
            planned_exit_date = date.today().isoformat()
        else:
            entry_plan = settings["entry_style"] + rsi_note
            exit_plan = (
                f"Review at {settings['review_time']} around {planned_exit_date}. "
                "Exit earlier if stop loss hits, or book/ trail if target is reached."
            )

        return {
            "mode": mode,
            "suggested_holding_days": holding_days,
            "horizon_label": settings["horizon_label"],
            "planned_exit_date": planned_exit_date,
            "entry_plan": entry_plan,
            "exit_plan": exit_plan,
        }

    @staticmethod
    def _business_day_after(start: date, business_days: int) -> str:
        return pd.bdate_range(start=start, periods=business_days + 1)[-1].date().isoformat()
