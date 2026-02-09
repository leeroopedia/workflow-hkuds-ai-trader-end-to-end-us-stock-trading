"""Portfolio performance metrics calculator.

Computes standard financial metrics from trading position logs:
- Cumulative Return (CR)
- Sortino Ratio (SR)
- Sharpe Ratio
- Volatility
- Maximum Drawdown (MDD)
- Calmar Ratio
- Win Rate

Usage:
    python -m src.tools.calculate_metrics path/to/position.jsonl
    python -m src.tools.calculate_metrics path/to/position.jsonl --verbose
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_position_data(position_file: Path) -> List[dict]:
    """Load position records from a JSONL file.

    Args:
        position_file: Path to position.jsonl.

    Returns:
        List of position record dicts.
    """
    records = []
    with open(position_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def load_price_data(price_file: Path) -> dict:
    """Load a single price JSON file.

    Args:
        price_file: Path to daily_prices_SYMBOL.json.

    Returns:
        Parsed JSON data.
    """
    with open(price_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_price_files(
    data_dir: Path,
    is_crypto: bool = False,
    is_astock: bool = False,
) -> Dict[str, dict]:
    """Load all price files from a directory.

    Args:
        data_dir: Directory containing daily_prices_*.json files.
        is_crypto: If True, look in crypto subdirectory.
        is_astock: If True, look in A_stock subdirectory.

    Returns:
        Dict mapping symbol -> time series data.
    """
    if is_crypto:
        search_dir = data_dir / "crypto" / "coin"
    elif is_astock:
        search_dir = data_dir / "A_stock" / "A_stock_data"
    else:
        search_dir = data_dir

    price_data = {}
    for price_file in search_dir.glob("daily_prices_*.json"):
        symbol = price_file.stem.replace("daily_prices_", "")
        try:
            data = load_price_data(price_file)
            ts_key = "Time Series (Daily)"
            if ts_key in data:
                price_data[symbol] = data[ts_key]
        except (json.JSONDecodeError, IOError) as exc:
            logger.warning("Failed to load %s: %s", price_file, exc)

    return price_data


def get_price_at_date(
    price_data: Dict[str, dict],
    symbol: str,
    date_str: str,
) -> Optional[float]:
    """Look up a stock's closing price on a given date.

    Falls back to the most recent available date if the exact date is missing.

    Args:
        price_data: Symbol -> time series mapping.
        symbol: Stock ticker.
        date_str: Date in YYYY-MM-DD format.

    Returns:
        Closing price as float, or None if not found.
    """
    if symbol not in price_data:
        return None

    ts = price_data[symbol]

    if date_str in ts:
        return float(ts[date_str].get("4. close", ts[date_str].get("4. sell price", 0)))

    # Fall back to nearest earlier date
    available = sorted([d for d in ts.keys() if d <= date_str], reverse=True)
    if available:
        entry = ts[available[0]]
        return float(entry.get("4. close", entry.get("4. sell price", 0)))

    return None


def calculate_portfolio_values(
    positions: List[dict],
    price_data: Dict[str, dict],
    is_crypto: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute daily portfolio values from position records and price data.

    Args:
        positions: List of position records from position.jsonl.
        price_data: Symbol -> time series mapping.
        is_crypto: Whether this is crypto trading (affects symbol handling).
        verbose: Log detailed info.

    Returns:
        DataFrame with columns: date, cash, stock_value, total_value.
    """
    rows = []
    seen_dates = set()

    for record in positions:
        date = record.get("date", "")
        if date in seen_dates:
            # Use the latest record for each date
            rows = [r for r in rows if r["date"] != date]
        seen_dates.add(date)

        pos = record.get("positions", {})
        cash = float(pos.get("CASH", 0))

        stock_value = 0.0
        for symbol, quantity in pos.items():
            if symbol == "CASH":
                continue
            quantity = float(quantity)
            if quantity == 0:
                continue

            price = get_price_at_date(price_data, symbol, date)
            if price is not None:
                stock_value += quantity * price
            elif verbose:
                logger.warning("No price for %s on %s", symbol, date)

        rows.append({
            "date": date,
            "cash": cash,
            "stock_value": stock_value,
            "total_value": cash + stock_value,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("date").reset_index(drop=True)
    return df


def calculate_metrics(
    portfolio_df: pd.DataFrame,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> Dict[str, Any]:
    """Calculate financial performance metrics from portfolio value history.

    Args:
        portfolio_df: DataFrame with 'total_value' column.
        periods_per_year: Trading periods per year (252 daily, 1638 hourly, 365 crypto).
        risk_free_rate: Annual risk-free rate for Sharpe calculation.

    Returns:
        Dict of metric name -> value.
    """
    if portfolio_df.empty or len(portfolio_df) < 2:
        return {"error": "Insufficient data for metrics calculation"}

    values = portfolio_df["total_value"].values
    initial_value = values[0]
    final_value = values[-1]

    # Daily returns
    returns = np.diff(values) / values[:-1]
    returns = returns[np.isfinite(returns)]

    if len(returns) == 0:
        return {"error": "No valid returns to calculate"}

    # Cumulative Return
    cr = (final_value - initial_value) / initial_value

    # Annualized Return
    n_periods = len(returns)
    annualized_return = (1 + cr) ** (periods_per_year / max(n_periods, 1)) - 1

    # Volatility (annualized)
    vol = np.std(returns, ddof=1) * np.sqrt(periods_per_year) if len(returns) > 1 else 0.0

    # Sharpe Ratio
    excess_returns = returns - risk_free_rate / periods_per_year
    sharpe = (
        np.mean(excess_returns) / np.std(excess_returns, ddof=1) * np.sqrt(periods_per_year)
        if np.std(excess_returns, ddof=1) > 0
        else 0.0
    )

    # Sortino Ratio (downside deviation)
    downside_returns = returns[returns < 0]
    downside_std = np.std(downside_returns, ddof=1) if len(downside_returns) > 1 else 0.0
    sortino = (
        np.mean(excess_returns) / downside_std * np.sqrt(periods_per_year)
        if downside_std > 0
        else 0.0
    )

    # Maximum Drawdown
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - running_max) / running_max
    mdd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Calmar Ratio
    calmar = annualized_return / abs(mdd) if abs(mdd) > 1e-10 else 0.0

    # Win Rate
    winning_days = np.sum(returns > 0)
    total_days = len(returns)
    win_rate = winning_days / total_days if total_days > 0 else 0.0

    # Average Win / Loss
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0

    return {
        "CR": round(cr, 6),
        "Annualized Return": round(annualized_return, 6),
        "SR": round(sortino, 4),
        "Sharpe Ratio": round(sharpe, 4),
        "Vol": round(vol, 6),
        "MDD": round(mdd, 6),
        "Calmar Ratio": round(calmar, 4),
        "Win Rate": round(win_rate, 4),
        "Average Win": round(avg_win, 6),
        "Average Loss": round(avg_loss, 6),
        "Initial Value": round(initial_value, 2),
        "Final Value": round(final_value, 2),
        "Number of Trades": total_days,
        "Date Range": f"{portfolio_df['date'].iloc[0]} to {portfolio_df['date'].iloc[-1]}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate portfolio performance metrics from position logs."
    )
    parser.add_argument(
        "position_file",
        type=Path,
        help="Path to position.jsonl file.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./data"),
        help="Directory containing price JSON files (default: ./data).",
    )
    parser.add_argument("--is-crypto", action="store_true", help="Crypto market mode.")
    parser.add_argument("--is-astock", action="store_true", help="A-share market mode.")
    parser.add_argument("--is-hourly", action="store_true", help="Hourly trading mode.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
    args = parser.parse_args()

    positions = load_position_data(args.position_file)
    if not positions:
        raise SystemExit("Error: No position records found.")

    price_data = load_all_price_files(args.data_dir, args.is_crypto, args.is_astock)
    if not price_data:
        raise SystemExit("Error: No price data loaded. Check --data-dir.")

    portfolio_df = calculate_portfolio_values(
        positions, price_data, args.is_crypto, args.verbose
    )

    periods = 252
    if args.is_hourly:
        periods = int(252 * 6.5)
    elif args.is_crypto:
        periods = 365

    metrics = calculate_metrics(portfolio_df, periods_per_year=periods)

    print("\n=== Portfolio Performance Metrics ===")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    # Save outputs
    output_dir = args.position_file.parent
    metrics_path = output_dir / "performance_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    csv_path = output_dir / "portfolio_values.csv"
    portfolio_df.to_csv(csv_path, index=False)
    print(f"Portfolio values saved to {csv_path}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    main()
