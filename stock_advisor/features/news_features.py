from __future__ import annotations


POSITIVE_WORDS = {
    "growth",
    "profit",
    "order",
    "acquisition",
    "expansion",
    "approval",
    "upgrade",
    "beats",
    "strong",
    "record",
}

NEGATIVE_WORDS = {
    "loss",
    "fraud",
    "downgrade",
    "investigation",
    "weak",
    "decline",
    "fall",
    "penalty",
    "default",
    "debt",
}


def score_news_items(news_items: list[dict] | None) -> dict:
    """Score news titles using a simple keyword sentiment approach."""
    if not news_items:
        return {"news_sentiment_score": 0.0, "news_count": 0}

    score = 0
    for item in news_items:
        title = str(item.get("title", "")).lower()
        score += sum(1 for word in POSITIVE_WORDS if word in title)
        score -= sum(1 for word in NEGATIVE_WORDS if word in title)

    normalized = max(-1.0, min(1.0, score / max(len(news_items), 1)))
    return {"news_sentiment_score": normalized, "news_count": len(news_items)}
