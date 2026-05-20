from __future__ import annotations

import math

from config import RISK_SETTINGS


class RiskEngine:
    """Calculates risk-based position sizing and trade levels."""

    def calculate_position(
        self,
        capital: float,
        risk_level: str,
        entry_price: float,
        atr: float,
        mode: str = "short_term",
    ) -> dict:
        """Return stop loss, target, quantity, capital used, and max loss."""
        if capital <= 0 or entry_price <= 0 or atr <= 0:
            return self._empty(entry_price)

        multipliers = {
            "short_term": (1.5, 3.0),
            "intraday": (0.8, 1.5),
            "mid_term": (2.5, 5.0),
        }
        stop_mult, target_mult = multipliers.get(mode, multipliers["short_term"])
        stop_loss = max(0.0, entry_price - stop_mult * atr)
        target = entry_price + target_mult * atr
        per_share_risk = entry_price - stop_loss

        if per_share_risk <= 0:
            return self._empty(entry_price)

        risk_percent = RISK_SETTINGS.get(risk_level, RISK_SETTINGS["medium"])
        risk_amount = capital * risk_percent
        quantity = math.floor(risk_amount / per_share_risk)
        capital_used = quantity * entry_price
        max_loss = quantity * per_share_risk
        risk_reward_ratio = (target - entry_price) / per_share_risk if per_share_risk > 0 else 0

        return {
            "entry_price": round(entry_price, 2),
            "stop_loss": round(stop_loss, 2),
            "target": round(target, 2),
            "quantity": int(quantity),
            "capital_used": round(capital_used, 2),
            "max_loss": round(max_loss, 2),
            "risk_reward_ratio": round(risk_reward_ratio, 2),
        }

    @staticmethod
    def _empty(entry_price: float) -> dict:
        return {
            "entry_price": round(entry_price, 2) if entry_price else 0.0,
            "stop_loss": 0.0,
            "target": 0.0,
            "quantity": 0,
            "capital_used": 0.0,
            "max_loss": 0.0,
            "risk_reward_ratio": 0.0,
        }
