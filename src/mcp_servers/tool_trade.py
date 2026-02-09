"""MCP tool server for executing simulated stock trades.

Provides buy() and sell() tools that update the agent's position log.
Uses file-based locking to prevent race conditions when multiple
agents or tools access the same position file concurrently.

Usage:
    python -m src.mcp_servers.tool_trade
"""

import fcntl
import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from fastmcp import FastMCP

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tools.general_tools import get_config_value, write_config_value
from src.tools.price_tools import get_latest_position, get_open_prices

load_dotenv()
logger = logging.getLogger(__name__)

mcp = FastMCP("TradeTools")


@contextmanager
def _position_lock(signature: str, log_path: str = "./data/agent_data"):
    """Acquire a file-based lock for position updates.

    Args:
        signature: Agent signature (determines lock file location).
        log_path: Base path for agent data.

    Yields:
        None (context manager for locking).
    """
    lock_dir = Path(log_path) / signature / "position"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = lock_dir / ".position.lock"

    fd = open(lock_file, "w")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        fd.close()


def _append_position_record(
    signature: str,
    record: dict,
    log_path: str = "./data/agent_data",
) -> None:
    """Append a position record to the agent's position.jsonl file.

    Args:
        signature: Agent signature.
        record: Position record dict.
        log_path: Base path for agent data.
    """
    position_file = Path(log_path) / signature / "position" / "position.jsonl"
    position_file.parent.mkdir(parents=True, exist_ok=True)
    with open(position_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@mcp.tool()
def buy(symbol: str, amount: int) -> Dict[str, Any]:
    """Buy shares of a stock at today's opening price.

    Validates the trade against available cash, fetches today's buy price,
    and updates the position log.

    Args:
        symbol: Stock ticker symbol (e.g., "AAPL", "NVDA").
        amount: Number of shares to buy (must be a positive integer).

    Returns:
        Dict with trade details and updated positions.
    """
    today_date = get_config_value("TODAY_DATE")
    signature = get_config_value("SIGNATURE")
    log_path = get_config_value("LOG_PATH", "./data/agent_data")
    market = get_config_value("MARKET", "us")

    if not today_date or not signature:
        return {"error": "Trading context not initialized (TODAY_DATE or SIGNATURE missing)"}

    if amount <= 0:
        return {"error": f"Amount must be positive, got {amount}"}

    # Get current price
    prices = get_open_prices(today_date, [symbol], market)
    price_key = f"{symbol}_price"
    if price_key not in prices:
        return {"error": f"No price available for {symbol} on {today_date}"}

    price = float(prices[price_key])
    total_cost = price * amount

    with _position_lock(signature, log_path):
        positions, max_id = get_latest_position(today_date, signature, log_path)
        cash = float(positions.get("CASH", 0))

        if total_cost > cash:
            return {
                "error": f"Insufficient cash. Need ${total_cost:.2f} but have ${cash:.2f}",
                "price": price,
                "amount": amount,
            }

        # Update positions
        new_positions = dict(positions)
        current_holding = float(new_positions.get(symbol, 0))
        new_positions[symbol] = current_holding + amount
        new_positions["CASH"] = cash - total_cost

        record = {
            "date": today_date,
            "id": max_id + 1,
            "this_action": {"action": "buy", "symbol": symbol, "amount": amount, "price": price},
            "positions": new_positions,
        }
        _append_position_record(signature, record, log_path)

    write_config_value("IF_TRADE", True)

    return {
        "status": "success",
        "action": "buy",
        "symbol": symbol,
        "amount": amount,
        "price": price,
        "total_cost": total_cost,
        "remaining_cash": new_positions["CASH"],
    }


@mcp.tool()
def sell(symbol: str, amount: int) -> Dict[str, Any]:
    """Sell shares of a stock at today's opening price.

    Validates the trade against current holdings, fetches today's sell price,
    and updates the position log.

    Args:
        symbol: Stock ticker symbol (e.g., "AAPL", "NVDA").
        amount: Number of shares to sell (must be a positive integer).

    Returns:
        Dict with trade details and updated positions.
    """
    today_date = get_config_value("TODAY_DATE")
    signature = get_config_value("SIGNATURE")
    log_path = get_config_value("LOG_PATH", "./data/agent_data")
    market = get_config_value("MARKET", "us")

    if not today_date or not signature:
        return {"error": "Trading context not initialized (TODAY_DATE or SIGNATURE missing)"}

    if amount <= 0:
        return {"error": f"Amount must be positive, got {amount}"}

    # Get current price
    prices = get_open_prices(today_date, [symbol], market)
    price_key = f"{symbol}_price"
    if price_key not in prices:
        return {"error": f"No price available for {symbol} on {today_date}"}

    price = float(prices[price_key])
    total_proceeds = price * amount

    with _position_lock(signature, log_path):
        positions, max_id = get_latest_position(today_date, signature, log_path)
        current_holding = float(positions.get(symbol, 0))

        if amount > current_holding:
            return {
                "error": f"Insufficient shares. Want to sell {amount} but hold {int(current_holding)}",
                "symbol": symbol,
                "current_holding": int(current_holding),
            }

        # Update positions
        new_positions = dict(positions)
        remaining = current_holding - amount
        if remaining == 0:
            new_positions.pop(symbol, None)
        else:
            new_positions[symbol] = remaining
        new_positions["CASH"] = float(new_positions.get("CASH", 0)) + total_proceeds

        record = {
            "date": today_date,
            "id": max_id + 1,
            "this_action": {"action": "sell", "symbol": symbol, "amount": amount, "price": price},
            "positions": new_positions,
        }
        _append_position_record(signature, record, log_path)

    write_config_value("IF_TRADE", True)

    return {
        "status": "success",
        "action": "sell",
        "symbol": symbol,
        "amount": amount,
        "price": price,
        "total_proceeds": total_proceeds,
        "remaining_cash": new_positions["CASH"],
    }


if __name__ == "__main__":
    port = int(os.environ.get("TRADE_HTTP_PORT", 8002))
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
