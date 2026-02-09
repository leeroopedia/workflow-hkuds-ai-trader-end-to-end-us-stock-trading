"""MCP tool server for fetching market news and sentiment from Alpha Vantage.

Provides the agent with access to recent financial news and sentiment
analysis for specific tickers or topics. Uses the Alpha Vantage
NEWS_SENTIMENT API endpoint.

Usage:
    python -m src.mcp_servers.tool_news
"""

import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from fastmcp import FastMCP

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tools.general_tools import get_config_value

load_dotenv()
logger = logging.getLogger(__name__)

mcp = FastMCP("MarketNews")

ALPHA_VANTAGE_BASE_URL = "https://www.alphavantage.co/query"


class AlphaVantageNewsTool:
    """Fetches market news and sentiment from the Alpha Vantage API."""

    def __init__(self) -> None:
        self.api_key = os.environ.get("ALPHAADVANTAGE_API_KEY", "")
        if not self.api_key:
            logger.warning("ALPHAADVANTAGE_API_KEY not set — news tool will be non-functional")

    def _fetch_news(
        self,
        tickers: Optional[str] = None,
        topics: Optional[str] = None,
        time_from: Optional[str] = None,
        time_to: Optional[str] = None,
        sort: str = "RELEVANCE",
        limit: int = 20,
    ) -> List[dict]:
        """Fetch news articles from Alpha Vantage NEWS_SENTIMENT API.

        Args:
            tickers: Comma-separated ticker symbols (e.g., "AAPL,MSFT").
            topics: Comma-separated topics (e.g., "technology,ipo").
            time_from: Start time in YYYYMMDDTHHMM format.
            time_to: End time in YYYYMMDDTHHMM format.
            sort: Sort order ("RELEVANCE", "LATEST", "EARLIEST").
            limit: Maximum articles to return.

        Returns:
            List of article dicts.
        """
        params: Dict[str, Any] = {
            "function": "NEWS_SENTIMENT",
            "apikey": self.api_key,
            "sort": sort,
            "limit": limit,
        }
        if tickers:
            params["tickers"] = tickers
        if topics:
            params["topics"] = topics
        if time_from:
            params["time_from"] = time_from
        if time_to:
            params["time_to"] = time_to

        try:
            response = requests.get(ALPHA_VANTAGE_BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as exc:
            logger.error("News API request failed: %s", exc)
            return []

        return data.get("feed", [])

    def search(
        self,
        query: str = "",
        tickers: Optional[str] = None,
        topics: Optional[str] = None,
    ) -> str:
        """Search for market news with date filtering based on simulation date.

        Args:
            query: Search description (for logging, not used in API call).
            tickers: Comma-separated ticker symbols.
            topics: Comma-separated topics.

        Returns:
            Formatted string of news articles.
        """
        today_date = get_config_value("TODAY_DATE", "")
        if today_date:
            try:
                dt = datetime.strptime(today_date[:10], "%Y-%m-%d")
                time_to = dt.strftime("%Y%m%dT2359")
                time_from = (dt - timedelta(days=30)).strftime("%Y%m%dT0000")
            except ValueError:
                time_from = None
                time_to = None
        else:
            time_from = None
            time_to = None

        articles = self._fetch_news(
            tickers=tickers,
            topics=topics,
            time_from=time_from,
            time_to=time_to,
        )

        if not articles:
            return "No news articles found for the given criteria."

        parts = []
        for article in articles:
            title = article.get("title", "Untitled")
            summary = article.get("summary", "")[:1000]
            published = article.get("time_published", "")
            source = article.get("source", "Unknown")
            sentiment = article.get("overall_sentiment_score", "N/A")

            # Ticker sentiments
            ticker_sentiments = article.get("ticker_sentiment", [])
            ticker_str = ", ".join(
                f"{ts.get('ticker', '?')}: {ts.get('ticker_sentiment_score', '?')}"
                for ts in ticker_sentiments
            )

            # Topics
            topic_list = article.get("topics", [])
            topics_str = ", ".join(t.get("topic", "") for t in topic_list)

            parts.append(
                f"Title: {title}\n"
                f"Summary: {summary}\n"
                f"Time Published: {published}\n"
                f"Source: {source}\n"
                f"Overall Sentiment: {sentiment}\n"
                f"Ticker Sentiment: {ticker_str}\n"
                f"Topics: {topics_str}\n"
            )

        return "\n---\n".join(parts)


_news_tool = AlphaVantageNewsTool()


@mcp.tool()
def get_market_news(
    query: str = "",
    tickers: str = "",
    topics: str = "",
) -> str:
    """Search for recent market news and sentiment analysis.

    Uses the Alpha Vantage NEWS_SENTIMENT API to find relevant articles.
    Results are filtered to the 30-day window ending at the current
    simulation date.

    Args:
        query: Description of what you're searching for (for context).
        tickers: Comma-separated stock tickers (e.g., "AAPL,MSFT").
        topics: Comma-separated topics (e.g., "technology,earnings").

    Returns:
        Formatted string of news articles with sentiment scores.

    Examples:
        get_market_news("tech sector outlook", tickers="AAPL,NVDA", topics="technology")
        get_market_news("market overview", topics="economy,financial_markets")
    """
    return _news_tool.search(
        query=query,
        tickers=tickers or None,
        topics=topics or None,
    )


if __name__ == "__main__":
    port = int(os.environ.get("SEARCH_HTTP_PORT", 8001))
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
