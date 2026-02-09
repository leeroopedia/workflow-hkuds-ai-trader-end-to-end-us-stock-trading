"""Fetch daily OHLCV price data from Alpha Vantage for NASDAQ-100 symbols.

Usage:
    python -m src.data.fetch_prices
    python -m src.data.fetch_prices --symbols AAPL MSFT NVDA
    python -m src.data.fetch_prices --output-dir ./data
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import List, Optional

import requests
from dotenv import load_dotenv

from src.data.symbols import BENCHMARK_SYMBOL, NASDAQ_100_SYMBOLS

load_dotenv()
logger = logging.getLogger(__name__)

ALPHA_VANTAGE_BASE_URL = "https://www.alphavantage.co/query"


def get_daily_price(
    symbol: str,
    api_key: str,
    output_dir: Path,
    outputsize: str = "full",
) -> Optional[Path]:
    """Fetch daily OHLCV data from Alpha Vantage for a single symbol.

    Args:
        symbol: Stock ticker symbol (e.g., "AAPL").
        api_key: Alpha Vantage API key.
        output_dir: Directory to write JSON files into.
        outputsize: "full" for 20+ years of data, "compact" for last 100 days.

    Returns:
        Path to the written JSON file, or None on failure.
    """
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "outputsize": outputsize,
        "apikey": api_key,
    }

    try:
        response = requests.get(ALPHA_VANTAGE_BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        logger.error("Failed to fetch %s: %s", symbol, exc)
        return None

    if "Error Message" in data or "Information" in data:
        msg = data.get("Error Message") or data.get("Information")
        logger.warning("API response for %s: %s", symbol, msg)
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"daily_prices_{symbol}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    logger.info("Saved %s -> %s", symbol, output_path)

    # For QQQ benchmark, also save an alias copy used by the metrics system
    if symbol == BENCHMARK_SYMBOL:
        alias_path = output_dir / f"Adaily_prices_{symbol}.json"
        with open(alias_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info("Saved benchmark alias -> %s", alias_path)

    return output_path


def fetch_all_prices(
    symbols: List[str],
    api_key: str,
    output_dir: Path,
    rate_limit_delay: float = 12.0,
) -> dict:
    """Fetch daily prices for multiple symbols with rate-limit handling.

    Alpha Vantage free tier allows 5 requests/minute, so a ~12s delay
    between requests keeps within limits.

    Args:
        symbols: List of ticker symbols to fetch.
        api_key: Alpha Vantage API key.
        output_dir: Directory for output JSON files.
        rate_limit_delay: Seconds to wait between API calls.

    Returns:
        Dict mapping symbol -> output path (or None on failure).
    """
    results = {}
    total = len(symbols)

    for i, symbol in enumerate(symbols, 1):
        logger.info("[%d/%d] Fetching %s...", i, total, symbol)
        path = get_daily_price(symbol, api_key, output_dir)
        results[symbol] = path

        if i < total:
            time.sleep(rate_limit_delay)

    succeeded = sum(1 for v in results.values() if v is not None)
    logger.info("Completed: %d/%d symbols fetched successfully.", succeeded, total)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch daily OHLCV prices from Alpha Vantage for NASDAQ-100 symbols."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Specific symbols to fetch. Defaults to all NASDAQ-100 + QQQ.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data"),
        help="Directory to save JSON files (default: ./data).",
    )
    parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=12.0,
        help="Seconds between API calls (default: 12.0 for free tier).",
    )
    args = parser.parse_args()

    api_key = os.environ.get("ALPHAADVANTAGE_API_KEY")
    if not api_key:
        raise SystemExit(
            "Error: ALPHAADVANTAGE_API_KEY environment variable not set.\n"
            "Get a free key at https://www.alphavantage.co/support/#api-key"
        )

    symbols = args.symbols or (NASDAQ_100_SYMBOLS + [BENCHMARK_SYMBOL])
    fetch_all_prices(symbols, api_key, args.output_dir, args.rate_limit_delay)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    main()
