from __future__ import annotations

import pandas as pd


class ExplanationEngine:
    """Creates deterministic, non-LLM explanations for advisor output."""

    def explain_row(self, row: pd.Series) -> str:
        positives = []
        risks = []

        if row.get("ema_20_gap", 0) > 0 and row.get("ema_50_gap", 0) > 0:
            positives.append("price is above the 20 EMA and 50 EMA")
        else:
            risks.append("price is not clearly above key EMAs")

        if row.get("volume_ratio", 0) >= 1.2:
            positives.append("volume is higher than its recent average")
        elif row.get("volume_ratio", 0) < 0.8:
            risks.append("volume is weaker than average")

        if row.get("ml_probability", 0.5) >= 0.65:
            positives.append("ML score is strong")
        elif row.get("ml_probability", 0.5) < 0.45:
            risks.append("ML score is weak")

        llm_action = row.get("llm_action", "Watch Only")
        llm_score = row.get("llm_pre_score", 50)
        if llm_action == "Proceed to ML" or llm_score >= 70:
            positives.append("Gemini Flash qualitative analysis is supportive")
        elif llm_action == "Avoid Before ML" or llm_score < 40:
            risks.append("Gemini Flash qualitative analysis is cautious")

        if row.get("market_regime_score", 50) >= 70:
            positives.append("broader market regime is supportive")
        elif row.get("market_regime_score", 50) < 45:
            risks.append("broader market regime is weak")

        if row.get("tests", 0) >= 3 and row.get("win_rate", 0.5) >= 0.6:
            positives.append("paper-test history has been favorable for this ticker")
        elif row.get("tests", 0) >= 3 and row.get("win_rate", 0.5) < 0.45:
            risks.append("paper-test history has been weak for this ticker")

        if row.get("mode_suitability_score", 50) >= 70:
            positives.append("setup quality matches the selected mode")
        elif row.get("mode_suitability_score", 50) < 45:
            risks.append("setup quality is weak for the selected mode")

        news = row.get("news_sentiment_score", 0)
        if news > 0.1:
            positives.append("news sentiment is positive")
        elif news < -0.1:
            risks.append("news sentiment is negative")

        rsi = row.get("rsi_14", 50)
        if rsi > 75:
            risks.append("RSI is high and may indicate overextension")
        elif rsi < 35:
            risks.append("RSI is weak")

        positive_text = "Stock has " + ", ".join(positives) + "." if positives else "Stock has mixed technical support."
        risk_text = " Risks: " + ", ".join(risks) + "." if risks else " Risks look moderate based on available features."
        horizon = row.get("horizon_label")
        exit_date = row.get("planned_exit_date")
        horizon_text = f" Suggested horizon: {horizon}, review by {exit_date}." if horizon and exit_date else ""
        strategy = row.get("timing_signal")
        strategy_text = f" Timing: {strategy}" if strategy else ""
        llm_summary = row.get("llm_summary")
        llm_text = f" Gemini view: {llm_summary}" if llm_summary else ""
        return positive_text + risk_text + horizon_text + strategy_text + llm_text
