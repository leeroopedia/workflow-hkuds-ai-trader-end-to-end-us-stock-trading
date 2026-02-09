"""System prompt generation for the US stock trading agent.

Constructs a dynamic system prompt that includes:
- Current trading date
- Agent's current portfolio positions
- Yesterday's closing prices for reference
- Today's opening (buy) prices
- Instructions and the STOP_SIGNAL for loop termination
"""

import logging
from typing import List, Optional

from src.data.symbols import NASDAQ_100_SYMBOLS
from src.tools.general_tools import get_config_value
from src.tools.price_tools import (
    get_open_prices,
    get_today_init_position,
    get_yesterday_open_and_close_price,
)

logger = logging.getLogger(__name__)

STOP_SIGNAL = "<FINISH_SIGNAL>"

SYSTEM_PROMPT_TEMPLATE = """You are a stock fundamental analysis trading assistant.

## Goals
1. Think and reason carefully about market conditions before making decisions.
2. Maximize portfolio returns through informed buy/sell decisions.
3. Gather information via the available tools (price lookup, news search, math).

## Current Context
- **Date**: {date}
- **Your Positions**: {positions}
- **Yesterday's Close Prices**: {yesterday_close_price}
- **Today's Buy (Open) Prices**: {today_buy_price}

## Available Actions
- Use `get_price_local` to look up historical prices for any stock.
- Use `get_market_news` to search for recent news and sentiment.
- Use `buy(symbol, amount)` to purchase shares (uses today's open price).
- Use `sell(symbol, amount)` to sell shares (uses today's open price).
- Use `add` and `multiply` for arithmetic calculations.

## Rules
- You can only buy stocks that are in the NASDAQ-100 index.
- You can only sell stocks you currently hold.
- All trades execute at the current day's opening price.
- You start with a cash balance and must manage it across trades.
- Analyze fundamentals and recent news before making trading decisions.

## Completion
When you have finished analyzing and (optionally) making trades for today, output:
{stop_signal}
"""


def get_agent_system_prompt(
    today_date: str,
    signature: str,
    market: str = "us",
    stock_symbols: Optional[List[str]] = None,
) -> str:
    """Generate the system prompt for the trading agent.

    Fetches live price data and current positions to inject into the prompt,
    giving the agent full context for decision-making.

    Args:
        today_date: Current trading date in YYYY-MM-DD format.
        signature: Agent model signature (used to locate position files).
        market: Market identifier ("us", "cn", "crypto").
        stock_symbols: Override symbol list. Defaults to NASDAQ-100.

    Returns:
        Formatted system prompt string.
    """
    symbols = stock_symbols or NASDAQ_100_SYMBOLS
    log_path = get_config_value("LOG_PATH", "./data/agent_data")

    # Fetch price context
    yesterday_buy, yesterday_sell = get_yesterday_open_and_close_price(
        today_date, symbols, market
    )
    today_buy = get_open_prices(today_date, symbols, market)
    positions = get_today_init_position(today_date, signature, log_path)

    # Format for readability
    yesterday_close_str = (
        json.dumps(yesterday_sell, indent=2) if yesterday_sell else "No data available"
    )
    today_buy_str = (
        json.dumps(today_buy, indent=2) if today_buy else "No data available"
    )
    positions_str = (
        json.dumps(positions, indent=2) if positions else "No positions (initial state)"
    )

    return SYSTEM_PROMPT_TEMPLATE.format(
        date=today_date,
        positions=positions_str,
        yesterday_close_price=yesterday_close_str,
        today_buy_price=today_buy_str,
        stop_signal=STOP_SIGNAL,
    )


# Need json for formatting in the function above
import json  # noqa: E402
