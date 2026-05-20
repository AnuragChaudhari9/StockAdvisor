from __future__ import annotations

from urllib.parse import quote_plus

import feedparser
import requests


class NewsDataClient:
    """Fetches company news using Google News RSS."""

    def fetch_company_news(self, company_name: str, max_items: int = 5) -> list[dict]:
        """Return recent news items for a company."""
        if not company_name:
            return []

        url = f"https://news.google.com/rss/search?q={quote_plus(company_name + ' stock India')}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            response = requests.get(
                url,
                timeout=6,
                headers={"User-Agent": "stock-advisor-research/1.0"},
            )
            response.raise_for_status()
            feed = feedparser.parse(response.content)
        except Exception:
            return []

        items = []
        for entry in feed.entries[:max_items]:
            items.append(
                {
                    "title": getattr(entry, "title", ""),
                    "link": getattr(entry, "link", ""),
                    "published": getattr(entry, "published", ""),
                    "source": getattr(getattr(entry, "source", None), "title", ""),
                }
            )
        return items
