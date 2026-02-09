#!/usr/bin/env python3
"""End-to-end pipeline: fetch data, merge, start MCP servers, and run the agent.

This is the main entry point for the complete trading workflow. It
orchestrates all six steps in sequence.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --config config/default_config.json
    python scripts/run_pipeline.py --skip-fetch   # Skip data fetching (if data already exists)
    python scripts/run_pipeline.py --help
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch_prices import fetch_all_prices
from src.data.merge_jsonl import merge_price_files
from src.data.symbols import BENCHMARK_SYMBOL, NASDAQ_100_SYMBOLS
from src.mcp_servers.service_manager import MCPServiceManager
from src.tools.general_tools import write_config_value

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load the JSON configuration file.

    Args:
        config_path: Path to the configuration JSON file.

    Returns:
        Parsed configuration dict.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_agent_class(agent_type: str):
    """Dynamically import and return the agent class for the given type.

    Args:
        agent_type: Agent type name (e.g., "BaseAgent").

    Returns:
        Agent class.
    """
    registry = {
        "BaseAgent": ("src.agent.base_agent", "BaseAgent"),
    }

    if agent_type not in registry:
        raise ValueError(
            f"Unknown agent_type: {agent_type}. Available: {list(registry.keys())}"
        )

    module_path, class_name = registry[agent_type]
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


async def run_agent(config: dict) -> None:
    """Run the trading agent with the given configuration.

    Args:
        config: Parsed configuration dict.
    """
    agent_type = config.get("agent_type", "BaseAgent")
    market = config.get("market", "us")
    date_range = config.get("date_range", {})
    init_date = os.environ.get("INIT_DATE", date_range.get("init_date", ""))
    end_date = os.environ.get("END_DATE", date_range.get("end_date", ""))
    agent_config = config.get("agent_config", {})
    log_config = config.get("log_config", {})
    log_path = log_config.get("log_path", "./data/agent_data")

    if not init_date or not end_date:
        raise ValueError("date_range.init_date and date_range.end_date are required")

    AgentClass = get_agent_class(agent_type)
    enabled_models = [m for m in config.get("models", []) if m.get("enabled", False)]

    if not enabled_models:
        raise ValueError("No models enabled in configuration. Set 'enabled': true for at least one model.")

    for model_cfg in enabled_models:
        signature = model_cfg["signature"]
        basemodel = model_cfg["basemodel"]

        logger.info("=== Starting agent: %s (model: %s) ===", signature, basemodel)

        # Set shared runtime config
        write_config_value("SIGNATURE", signature)
        write_config_value("MARKET", market)
        write_config_value("LOG_PATH", log_path)
        write_config_value("IF_TRADE", False)

        agent = AgentClass(
            signature=signature,
            basemodel=basemodel,
            log_path=log_path,
            max_steps=agent_config.get("max_steps", 30),
            max_retries=agent_config.get("max_retries", 3),
            base_delay=agent_config.get("base_delay", 1.0),
            openai_base_url=model_cfg.get("openai_base_url", ""),
            openai_api_key=model_cfg.get("openai_api_key", ""),
            initial_cash=agent_config.get("initial_cash", 10000.0),
            init_date=init_date,
            market=market,
            verbose=agent_config.get("verbose", True),
        )

        # Register agent (create initial position)
        agent.register_agent()

        # Initialize MCP connections and LLM
        await agent.initialize()

        # Run the trading loop
        await agent.run_date_range(init_date, end_date)

        # Show results
        summary = agent.get_position_summary()
        logger.info("=== Results for %s ===", signature)
        logger.info("  Latest date: %s", summary.get("latest_date"))
        logger.info("  Positions: %s", json.dumps(summary.get("positions", {}), indent=2))
        logger.info("  Total records: %s", summary.get("total_records"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default_config.json",
        help="Path to configuration JSON file (default: config/default_config.json).",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip data fetching step (use existing data files).",
    )
    parser.add_argument(
        "--skip-merge",
        action="store_true",
        help="Skip data merge step (use existing merged.jsonl).",
    )
    parser.add_argument(
        "--skip-mcp",
        action="store_true",
        help="Skip MCP server startup (assumes servers are already running).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_dir = Path("./data")

    # Step 1: Fetch price data
    if not args.skip_fetch:
        logger.info("Step 1: Fetching price data...")
        api_key = os.environ.get("ALPHAADVANTAGE_API_KEY")
        if not api_key:
            raise SystemExit(
                "ALPHAADVANTAGE_API_KEY required for data fetching. "
                "Use --skip-fetch if data already exists."
            )
        symbols = NASDAQ_100_SYMBOLS + [BENCHMARK_SYMBOL]
        fetch_all_prices(symbols, api_key, data_dir)
    else:
        logger.info("Step 1: Skipped (--skip-fetch)")

    # Step 2: Merge into JSONL
    if not args.skip_merge:
        logger.info("Step 2: Merging price data into JSONL...")
        merged_path = data_dir / "merged.jsonl"
        count = merge_price_files(data_dir, merged_path)
        if count == 0:
            raise SystemExit("No data merged. Ensure price files exist in data/.")
    else:
        logger.info("Step 2: Skipped (--skip-merge)")

    # Step 3: Start MCP servers
    mcp_manager = None
    if not args.skip_mcp:
        logger.info("Step 3: Starting MCP tool servers...")
        mcp_manager = MCPServiceManager()
        if not mcp_manager.start_all_services():
            raise SystemExit("MCP services failed to start. Check logs/ directory.")
        time.sleep(2)  # Extra settle time
    else:
        logger.info("Step 3: Skipped (--skip-mcp)")

    # Steps 4-6: Configure, run agent, and review results
    try:
        logger.info("Steps 4-6: Running trading agent...")
        asyncio.run(run_agent(config))
        logger.info("Pipeline completed successfully!")
    finally:
        if mcp_manager:
            mcp_manager.stop_all_services()


if __name__ == "__main__":
    main()
