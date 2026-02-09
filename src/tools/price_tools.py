"""Price lookup and position management tools for the trading agent.

Provides functions to:
- Look up prices from merged.jsonl
- Track and query agent positions
- Detect trading days from available data
- Record no-trade outcomes
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.data.symbols import NASDAQ_100_SYMBOLS
from src.tools.general_tools import get_config_value, write_config_value

logger = logging.getLogger(__name__)


def get_merged_file_path(market: str = "us") -> Path:
    """Get the path to the merged JSONL file for the given market.

    Args:
        market: Market identifier ("us", "cn", or "crypto").

    Returns:
        Path to the merged.jsonl file.
    """
    paths = {
        "us": Path("data/merged.jsonl"),
        "cn": Path("data/A_stock/merged.jsonl"),
        "crypto": Path("data/crypto/crypto_merged.jsonl"),
    }
    return paths.get(market, paths["us"])


def _load_merged_data(merged_path: Path) -> List[dict]:
    """Load all records from a merged JSONL file.

    Args:
        merged_path: Path to the JSONL file.

    Returns:
        List of parsed JSON records.
    """
    records = []
    if not merged_path.exists():
        logger.warning("Merged file not found: %s", merged_path)
        return records

    with open(merged_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def is_trading_day(date: str, market: str = "us") -> bool:
    """Check if a given date is a trading day by looking it up in merged data.

    Args:
        date: Date string in YYYY-MM-DD format.
        market: Market identifier.

    Returns:
        True if the date has price data for at least one symbol.
    """
    merged_path = get_merged_file_path(market)
    records = _load_merged_data(merged_path)

    for record in records:
        time_series = record.get("time_series", {})
        if date in time_series:
            return True

    return False


def get_all_trading_days(market: str = "us") -> List[str]:
    """Extract all unique trading dates from the merged data.

    Args:
        market: Market identifier.

    Returns:
        Sorted list of date strings.
    """
    merged_path = get_merged_file_path(market)
    records = _load_merged_data(merged_path)

    dates = set()
    for record in records:
        time_series = record.get("time_series", {})
        dates.update(time_series.keys())

    return sorted(dates)


def get_open_prices(
    today_date: str,
    symbols: Optional[List[str]] = None,
    market: str = "us",
) -> Dict[str, str]:
    """Get opening (buy) prices for the given date and symbols.

    Args:
        today_date: Date string in YYYY-MM-DD format.
        symbols: List of symbols to look up. Defaults to NASDAQ-100.
        market: Market identifier.

    Returns:
        Dict mapping "{symbol}_price" to the buy price string.
    """
    symbols = symbols or NASDAQ_100_SYMBOLS
    merged_path = get_merged_file_path(market)
    records = _load_merged_data(merged_path)

    prices = {}
    symbol_set = set(symbols)

    for record in records:
        symbol = record.get("symbol", "")
        if symbol not in symbol_set:
            continue

        ts = record.get("time_series", {})
        if today_date in ts:
            day_data = ts[today_date]
            buy_price = day_data.get("1. buy price")
            if buy_price is not None:
                prices[f"{symbol}_price"] = buy_price

    return prices


def get_yesterday_open_and_close_price(
    today_date: str,
    symbols: Optional[List[str]] = None,
    market: str = "us",
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Get yesterday's buy and sell prices for the given symbols.

    Args:
        today_date: Current date string in YYYY-MM-DD format.
        symbols: List of symbols. Defaults to NASDAQ-100.
        market: Market identifier.

    Returns:
        Tuple of (buy_prices_dict, sell_prices_dict).
    """
    symbols = symbols or NASDAQ_100_SYMBOLS
    merged_path = get_merged_file_path(market)
    records = _load_merged_data(merged_path)

    yesterday = _get_previous_trading_date(today_date, records)
    if not yesterday:
        return {}, {}

    buy_prices = {}
    sell_prices = {}
    symbol_set = set(symbols)

    for record in records:
        symbol = record.get("symbol", "")
        if symbol not in symbol_set:
            continue

        ts = record.get("time_series", {})
        if yesterday in ts:
            day_data = ts[yesterday]
            buy = day_data.get("1. buy price")
            sell = day_data.get("4. sell price")
            if buy is not None:
                buy_prices[f"{symbol}_buy"] = buy
            if sell is not None:
                sell_prices[f"{symbol}_sell"] = sell

    return buy_prices, sell_prices


def _get_previous_trading_date(
    today_date: str, records: List[dict]
) -> Optional[str]:
    """Find the most recent trading date before today_date.

    Args:
        today_date: Current date string.
        records: Loaded merged JSONL records.

    Returns:
        Previous trading date string, or None.
    """
    all_dates = set()
    for record in records:
        all_dates.update(record.get("time_series", {}).keys())

    past_dates = sorted([d for d in all_dates if d < today_date], reverse=True)
    return past_dates[0] if past_dates else None


def get_today_init_position(
    today_date: str,
    signature: str,
    log_path: str = "./data/agent_data",
) -> Dict[str, Any]:
    """Get the agent's opening positions for today.

    Reads from position.jsonl and returns the most recent position record
    that is on or before today_date.

    Args:
        today_date: Current date string.
        signature: Agent model signature (folder name).
        log_path: Base path for agent data.

    Returns:
        Dict of positions (symbol -> quantity, including CASH).
    """
    position_file = Path(log_path) / signature / "position" / "position.jsonl"
    if not position_file.exists():
        return {}

    positions = {}
    with open(position_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                record_date = record.get("date", "")
                if record_date <= today_date:
                    positions = record.get("positions", {})
            except json.JSONDecodeError:
                continue

    return positions


def get_latest_position(
    today_date: str,
    signature: str,
    log_path: str = "./data/agent_data",
) -> Tuple[Dict[str, Any], int]:
    """Get the agent's most recent position and record ID.

    Prefers records from today; falls back to the most recent prior record.

    Args:
        today_date: Current date string.
        signature: Agent model signature.
        log_path: Base path for agent data.

    Returns:
        Tuple of (positions dict, max record ID).
    """
    position_file = Path(log_path) / signature / "position" / "position.jsonl"
    if not position_file.exists():
        return {}, 0

    positions = {}
    max_id = 0

    with open(position_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                record_date = record.get("date", "")
                record_id = record.get("id", 0)
                if record_date <= today_date and record_id >= max_id:
                    positions = record.get("positions", {})
                    max_id = record_id
            except json.JSONDecodeError:
                continue

    return positions, max_id


def add_no_trade_record(
    today_date: str,
    signature: str,
    log_path: str = "./data/agent_data",
) -> None:
    """Record a no-trade action for the given date.

    Appends a position record with action "no_trade" to position.jsonl,
    carrying forward the current positions unchanged.

    Args:
        today_date: Current date string.
        signature: Agent model signature.
        log_path: Base path for agent data.
    """
    positions, max_id = get_latest_position(today_date, signature, log_path)

    record = {
        "date": today_date,
        "id": max_id + 1,
        "this_action": {"action": "no_trade"},
        "positions": positions,
    }

    position_file = Path(log_path) / signature / "position" / "position.jsonl"
    position_file.parent.mkdir(parents=True, exist_ok=True)

    with open(position_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    logger.info("Recorded no-trade for %s on %s", signature, today_date)
