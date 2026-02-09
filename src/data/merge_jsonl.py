"""Merge individual per-symbol JSON files into a single JSONL file.

The merger performs three key transformations:
1. Filters to only NASDAQ-100 symbols
2. Renames price fields: "1. open" -> "1. buy price", "4. close" -> "4. sell price"
3. Masks the latest date's sell price to prevent look-ahead bias

Usage:
    python -m src.data.merge_jsonl
    python -m src.data.merge_jsonl --data-dir ./data --output ./data/merged.jsonl
"""

import argparse
import glob
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from src.data.symbols import NASDAQ_100_SYMBOLS

logger = logging.getLogger(__name__)


def _rename_price_fields(time_series: Dict[str, dict]) -> Dict[str, dict]:
    """Rename OHLCV fields to buy/sell price convention.

    Transforms:
        "1. open"  -> "1. buy price"
        "4. close" -> "4. sell price"

    All other fields (2. high, 3. low, 5. volume) are preserved as-is.
    """
    renamed = {}
    for date_key, prices in time_series.items():
        new_prices = {}
        for field, value in prices.items():
            if field == "1. open":
                new_prices["1. buy price"] = value
            elif field == "4. close":
                new_prices["4. sell price"] = value
            else:
                new_prices[field] = value
        renamed[date_key] = new_prices
    return renamed


def _mask_latest_date(time_series: Dict[str, dict]) -> Dict[str, dict]:
    """Remove sell price from the most recent date to prevent look-ahead bias.

    The agent should only have access to the buy (open) price for the
    current day, not the close price which represents future information.
    """
    if not time_series:
        return time_series

    sorted_dates = sorted(time_series.keys(), reverse=True)
    latest_date = sorted_dates[0]

    latest_entry = time_series[latest_date]
    masked_entry = {
        k: v for k, v in latest_entry.items() if k != "4. sell price"
    }
    time_series[latest_date] = masked_entry

    return time_series


def merge_price_files(
    data_dir: Path,
    output_path: Path,
    symbols: Optional[List[str]] = None,
) -> int:
    """Merge individual daily price JSON files into a single JSONL file.

    Args:
        data_dir: Directory containing daily_prices_*.json files.
        output_path: Path for the output merged.jsonl file.
        symbols: List of symbols to include. Defaults to NASDAQ-100.

    Returns:
        Number of symbols successfully merged.
    """
    allowed_symbols = set(symbols or NASDAQ_100_SYMBOLS)
    pattern = str(data_dir / "daily_prices_*.json")
    files = glob.glob(pattern)

    if not files:
        logger.warning("No price files found matching: %s", pattern)
        return 0

    merged_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as out_f:
        for filepath in sorted(files):
            filename = Path(filepath).stem  # e.g., "daily_prices_AAPL"
            parts = filename.replace("daily_prices_", "").replace("daily_price_", "")
            symbol = parts.strip("_")

            if symbol not in allowed_symbols:
                logger.debug("Skipping %s (not in symbol list)", symbol)
                continue

            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError) as exc:
                logger.warning("Failed to read %s: %s", filepath, exc)
                continue

            ts_key = "Time Series (Daily)"
            if ts_key not in data:
                logger.warning("No '%s' key in %s", ts_key, filepath)
                continue

            time_series = data[ts_key]
            time_series = _rename_price_fields(time_series)
            time_series = _mask_latest_date(time_series)

            record = {
                "symbol": symbol,
                "meta": data.get("Meta Data", {}),
                "time_series": time_series,
            }

            out_f.write(json.dumps(record) + "\n")
            merged_count += 1
            logger.info("Merged %s (%d dates)", symbol, len(time_series))

    logger.info(
        "Merge complete: %d symbols written to %s", merged_count, output_path
    )
    return merged_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge individual price JSON files into a JSONL file."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./data"),
        help="Directory containing daily_prices_*.json files (default: ./data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./data/merged.jsonl"),
        help="Output JSONL file path (default: ./data/merged.jsonl).",
    )
    args = parser.parse_args()

    count = merge_price_files(args.data_dir, args.output)
    if count == 0:
        raise SystemExit("Error: No symbols were merged. Check data directory.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    main()
