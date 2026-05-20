from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from config import FEATURE_COLUMNS_PATH, MODEL_PATH
from ml.dataset_builder import DATASET_PATH, build_dataset


FEATURE_COLUMNS = [
    "daily_return",
    "return_5d",
    "return_10d",
    "ema_20_gap",
    "ema_50_gap",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "atr_14",
    "volume_ratio",
    "body_size",
    "upper_wick",
    "lower_wick",
    "candle_range",
    "is_bullish",
    "is_bearish",
    "is_doji",
    "is_hammer",
    "is_bullish_engulfing",
    "is_bearish_engulfing",
]


def _make_model():
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )
    except Exception:
        return RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)


def train_model(dataset_path=DATASET_PATH) -> None:
    """Train and persist the stock classifier."""
    if not dataset_path.exists():
        dataset = build_dataset(output_path=dataset_path)
    else:
        dataset = pd.read_csv(dataset_path)

    dataset = dataset.sort_values(["Ticker", "Date"] if "Ticker" in dataset.columns else ["ticker", "Date"])
    feature_columns = [col for col in FEATURE_COLUMNS if col in dataset.columns]
    dataset = dataset.dropna(subset=feature_columns + ["target"])

    if dataset.empty or len(dataset) < 100:
        raise ValueError("Not enough training data. Build a larger dataset before training.")

    split_index = int(len(dataset) * 0.8)
    train_df = dataset.iloc[:split_index]
    test_df = dataset.iloc[split_index:]

    x_train = train_df[feature_columns]
    y_train = train_df["target"].astype(int)
    x_test = test_df[feature_columns]
    y_test = test_df["target"].astype(int)

    model = _make_model()
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.3f}")
    print(f"Recall: {recall_score(y_test, predictions, zero_division=0):.3f}")
    try:
        print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.3f}")
    except ValueError:
        print("ROC-AUC: unavailable because test set has one class")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_columns, FEATURE_COLUMNS_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
