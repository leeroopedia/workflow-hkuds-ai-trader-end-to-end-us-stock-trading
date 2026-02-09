"""MCP tool server for local price data lookup.

Reads from the merged JSONL file and returns OHLCV data for a given
symbol and date. Enforces date masking: for the current trading date,
only the buy (open) price is returned to prevent look-ahead bias.

Usage:
    python -m src.mcp_servers.tool_get_price_local
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastmcp import FastMCP

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tools.general_tools import get_config_value

load_dotenv()
logger = logging.getLogger(__name__)

mcp = FastMCP("LocalPrices")


def _get_merged_data_path() -> Path:
    """Determine the merged JSONL file path based on market config."""
    market = get_config_value("MARKET", "us")
    paths = {
        "us": Path("data/merged.jsonl"),
        "cn": Path("data/A_stock/merged.jsonl"),
        "crypto": Path("data/crypto/crypto_merged.jsonl"),
    }
    return paths.get(market, paths["us"])


def _load_symbol_data(symbol: str) -> Optional[dict]:
    """Load time series data for a specific symbol from merged JSONL.

    Args:
        symbol: Stock ticker symbol.

    Returns:
        Time series dict, or None if not found.
    """
    merged_path = _get_merged_data_path()
    if not merged_path.exists():
        return None

    with open(merged_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if record.get("symbol") == symbol:
                    return record.get("time_series", {})
            except json.JSONDecodeError:
                continue

    return None


@mcp.tool()
def get_price_local(symbol: str, date: str) -> Dict[str, Any]:
    """Look up historical price data for a stock on a specific date.

    Returns OHLCV data from the local merged dataset. For the current
    trading date, only the opening (buy) price is returned to prevent
    look-ahead bias.

    Args:
        symbol: Stock ticker symbol (e.g., "AAPL", "NVDA").
        date: Date in YYYY-MM-DD format.

    Returns:
        Dict with price data or an error message.

    Examples:
        get_price_local("AAPL", "2025-10-15")
        -> {"symbol": "AAPL", "date": "2025-10-15", "open": "231.50", ...}
    """
    # Validate date format
    try:
        datetime.strptime(date[:10], "%Y-%m-%d")
    except ValueError:
        return {"error": f"Invalid date format: {date}. Expected YYYY-MM-DD."}

    time_series = _load_symbol_data(symbol)
    if time_series is None:
        return {"error": f"Symbol '{symbol}' not found in local data."}

    # Look up the requested date
    day_data = time_series.get(date)
    if day_data is None:
        # Show available date range for debugging
        available = sorted(time_series.keys())
        sample = available[:3] + ["..."] + available[-3:] if len(available) > 6 else available
        return {
            "error": f"No data for {symbol} on {date}.",
            "available_dates_sample": sample,
        }

    # Check if this is the current trading date (mask future data)
    today_date = get_config_value("TODAY_DATE", "")
    if date == today_date:
        # Only return the buy (open) price — close is future information
        return {
            "symbol": symbol,
            "date": date,
            "open": day_data.get("1. buy price", "N/A"),
            "note": "Only open price available for current date (no look-ahead).",
        }

    # Return full OHLCV for historical dates
    return {
        "symbol": symbol,
        "date": date,
        "open": day_data.get("1. buy price", "N/A"),
        "high": day_data.get("2. high", "N/A"),
        "low": day_data.get("3. low", "N/A"),
        "close": day_data.get("4. sell price", "N/A"),
        "volume": day_data.get("5. volume", "N/A"),
    }


if __name__ == "__main__":
    port = int(os.environ.get("GETPRICE_HTTP_PORT", 8003))
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
