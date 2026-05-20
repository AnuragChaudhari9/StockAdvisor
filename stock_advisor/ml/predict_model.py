from __future__ import annotations

import joblib
import pandas as pd

from config import FEATURE_COLUMNS_PATH, MODEL_PATH


class ModelPredictor:
    """Loads a saved model and predicts probabilities for latest feature rows."""

    def __init__(self, model_path=MODEL_PATH, feature_columns_path=FEATURE_COLUMNS_PATH) -> None:
        self.model_path = model_path
        self.feature_columns_path = feature_columns_path
        self.model = None
        self.feature_columns: list[str] = []
        self.warning: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists() or not self.feature_columns_path.exists():
            self.warning = "ML model is not trained yet. Short-term mode uses direct metric prediction; other modes use a neutral 0.50 ML score until you train the model."
            return
        try:
            self.model = joblib.load(self.model_path)
            self.feature_columns = joblib.load(self.feature_columns_path)
        except Exception:
            self.model = None
            self.feature_columns = []
            self.warning = "ML model could not be loaded, so the ML stage is using a neutral 0.50 score."

    def predict(self, feature_rows: pd.DataFrame) -> pd.DataFrame:
        """Return ticker-level ML probabilities."""
        result = pd.DataFrame({"ticker": feature_rows.get("ticker", pd.Series(dtype=str))})
        if feature_rows.empty:
            result["ml_probability"] = []
            result["model_warning"] = self.warning
            return result

        if self.model is None or not self.feature_columns:
            result["ml_probability"] = 0.5
            result["model_warning"] = self.warning
            return result

        x = feature_rows.reindex(columns=self.feature_columns).fillna(0)
        try:
            result["ml_probability"] = self.model.predict_proba(x)[:, 1]
            result["model_warning"] = None
        except Exception:
            result["ml_probability"] = 0.5
            result["model_warning"] = "ML prediction failed, so the ML stage used a neutral 0.50 score."
        return result
