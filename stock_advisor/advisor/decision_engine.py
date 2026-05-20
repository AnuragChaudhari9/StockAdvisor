from __future__ import annotations

import pandas as pd

from advisor.explanation_engine import ExplanationEngine
from advisor.time_horizon import TimeHorizonPlanner


class DecisionEngine:
    """Combines opportunity, ML, news, and risk context into final recommendations."""

    def __init__(self) -> None:
        self.explainer = ExplanationEngine()
        self.horizon_planner = TimeHorizonPlanner()

    def rank_recommendations(
        self,
        candidates: pd.DataFrame,
        predictions: pd.DataFrame,
        mode: str = "short_term",
        market_regime: dict | None = None,
        reliability: pd.DataFrame | None = None,
        llm_analysis: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Return ranked recommendations with final scores and explanations."""
        if candidates.empty:
            return pd.DataFrame()

        df = candidates.merge(predictions, on="ticker", how="left")
        if llm_analysis is not None and not llm_analysis.empty:
            df = df.merge(llm_analysis, on="ticker", how="left")
        else:
            df["llm_pre_score"] = 50.0
            df["llm_sentiment_score"] = 0.0
            df["llm_confidence"] = 0.0
            df["llm_action"] = "Watch Only"
            df["llm_summary"] = "Gemini Flash analysis was not available."
            df["llm_catalysts"] = ""
            df["llm_risks"] = ""
            df["llm_warning"] = None

        if reliability is not None and not reliability.empty:
            df = df.merge(reliability, on="ticker", how="left", suffixes=("", "_reliability"))
        else:
            df["tests"] = 0
            df["win_rate"] = 0.5
            df["average_return"] = 0.0

        df["tests"] = df["tests"].fillna(0)
        df["win_rate"] = df["win_rate"].fillna(0.5)
        df["average_return"] = df["average_return"].fillna(0.0)
        df["ml_probability"] = df["ml_probability"].fillna(0.5)
        df["news_sentiment_score"] = df["news_sentiment_score"].fillna(0.0)
        df["llm_pre_score"] = df["llm_pre_score"].fillna(50.0)
        df["llm_sentiment_score"] = df["llm_sentiment_score"].fillna(0.0)
        df["llm_confidence"] = df["llm_confidence"].fillna(0.0)
        df["llm_action"] = df["llm_action"].fillna("Watch Only")
        df["risk_reward_ratio"] = self._mode_risk_reward(mode)

        regime_score = 50.0
        regime_label = "Unknown"
        if market_regime:
            regime_score = float(market_regime.get("regime_score", 50.0) or 50.0)
            regime_label = str(market_regime.get("regime", "Unknown"))
        df["market_regime"] = regime_label
        df["market_regime_score"] = regime_score
        df["reliability_score"] = df.apply(self._reliability_score, axis=1)

        news_component = ((df["news_sentiment_score"] + 1) / 2) * 100
        risk_reward_component = (df["risk_reward_ratio"].clip(0, 3) / 3) * 100
        df["final_score"] = (
            0.25 * df["opportunity_score"]
            + 0.25 * df["llm_pre_score"]
            + 0.25 * (df["ml_probability"] * 100)
            + 0.05 * news_component
            + 0.05 * risk_reward_component
            + 0.10 * df["market_regime_score"]
            + 0.05 * df["reliability_score"]
        ).round(2)
        df.loc[df["llm_action"] == "Avoid Before ML", "final_score"] = (
            df.loc[df["llm_action"] == "Avoid Before ML", "final_score"] - 15
        ).clip(lower=0)
        df.loc[df["llm_action"] == "Proceed to ML", "final_score"] = (
            df.loc[df["llm_action"] == "Proceed to ML", "final_score"] + 5
        ).clip(upper=100)
        df["decision"] = df["final_score"].apply(self._decision_label)
        df.loc[df["llm_action"] == "Avoid Before ML", "decision"] = "Avoid"
        horizon_rows = [
            self.horizon_planner.plan(mode, float(row["final_score"]), float(row.get("rsi_14", 50) or 50))
            for _, row in df.iterrows()
        ]
        df = pd.concat([df.reset_index(drop=True), pd.DataFrame(horizon_rows).reset_index(drop=True)], axis=1)
        df["explanation"] = df.apply(self.explainer.explain_row, axis=1)
        return df.sort_values("final_score", ascending=False).reset_index(drop=True)

    @staticmethod
    def _decision_label(score: float) -> str:
        if score >= 75:
            return "Strong Candidate"
        if score >= 60:
            return "Watchlist Candidate"
        if score >= 45:
            return "Weak Watch"
        return "Avoid"

    @staticmethod
    def _mode_risk_reward(mode: str) -> float:
        ratios = {
            "intraday": 1.5 / 0.8,
            "short_term": 3.0 / 1.5,
            "mid_term": 5.0 / 2.5,
        }
        return ratios.get(mode, ratios["short_term"])

    @staticmethod
    def _reliability_score(row: pd.Series) -> float:
        tests = float(row.get("tests", 0) or 0)
        win_rate = float(row.get("win_rate", 0.5) or 0.5)
        if tests <= 0:
            return 50.0
        confidence_weight = min(tests / 5, 1)
        return round(50 + ((win_rate * 100) - 50) * confidence_weight, 2)
