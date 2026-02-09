"""Core trading agent using LangChain with MCP tool integration.

The BaseAgent orchestrates the daily trading loop:
1. Connects to MCP tool servers for price lookup, trading, news, and math
2. Creates a LangChain agent with an OpenAI-compatible LLM
3. For each trading day, generates a context-rich system prompt
4. Runs a multi-step reasoning loop until the agent signals completion
5. Records trading outcomes (trades or no-trade) to position logs
"""

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

from src.data.symbols import NASDAQ_100_SYMBOLS
from src.prompts.agent_prompt import STOP_SIGNAL, get_agent_system_prompt
from src.tools.general_tools import (
    extract_conversation,
    extract_tool_messages,
    get_config_value,
    write_config_value,
)
from src.tools.price_tools import (
    add_no_trade_record,
    get_latest_position,
    is_trading_day,
)

logger = logging.getLogger(__name__)


class DeepSeekChatOpenAI(ChatOpenAI):
    """Custom ChatOpenAI wrapper for DeepSeek models.

    DeepSeek models return tool call arguments as JSON strings rather than
    parsed dicts. This wrapper normalizes the response format for
    compatibility with LangChain's tool calling infrastructure.
    """

    def _post_process_response(self, response: Any) -> Any:
        """Fix tool_call arguments from JSON strings to dicts."""
        if hasattr(response, "generations"):
            for gen_list in response.generations:
                for gen in gen_list:
                    msg = gen.message
                    if hasattr(msg, "tool_calls"):
                        for tc in msg.tool_calls:
                            if isinstance(tc.get("args"), str):
                                try:
                                    tc["args"] = json.loads(tc["args"])
                                except (json.JSONDecodeError, TypeError):
                                    pass
        return response


class BaseAgent:
    """LLM-powered trading agent for US stock backtesting.

    Attributes:
        signature: Unique identifier for this agent run.
        basemodel: LLM model identifier (e.g., "openai/gpt-4o").
        stock_symbols: List of tradeable stock symbols.
        market: Market type ("us", "cn", "crypto").
        max_steps: Maximum reasoning iterations per trading day.
        max_retries: Retry count for failed LLM API calls.
        initial_cash: Starting portfolio cash balance.
    """

    def __init__(
        self,
        signature: str,
        basemodel: str,
        stock_symbols: Optional[List[str]] = None,
        mcp_config: Optional[Dict[str, Any]] = None,
        log_path: str = "./data/agent_data",
        max_steps: int = 30,
        max_retries: int = 3,
        base_delay: float = 1.0,
        openai_base_url: str = "",
        openai_api_key: str = "",
        initial_cash: float = 10000.0,
        init_date: str = "",
        market: str = "us",
        verbose: bool = True,
    ):
        self.signature = signature
        self.basemodel = basemodel
        self.stock_symbols = stock_symbols or NASDAQ_100_SYMBOLS
        self.mcp_config = mcp_config or self._get_default_mcp_config()
        self.log_path = log_path
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.openai_base_url = openai_base_url
        self.openai_api_key = openai_api_key
        self.initial_cash = initial_cash
        self.init_date = init_date
        self.market = market
        self.verbose = verbose

        # Initialized in async initialize()
        self.client: Optional[MultiServerMCPClient] = None
        self.tools: List[Any] = []
        self.model: Optional[ChatOpenAI] = None

    @staticmethod
    def _get_default_mcp_config() -> Dict[str, dict]:
        """Return default MCP server configuration with standard ports.

        Returns:
            Dict mapping service name to connection config.
        """
        import os

        math_port = int(os.environ.get("MATH_HTTP_PORT", 8000))
        search_port = int(os.environ.get("SEARCH_HTTP_PORT", 8001))
        trade_port = int(os.environ.get("TRADE_HTTP_PORT", 8002))
        price_port = int(os.environ.get("GETPRICE_HTTP_PORT", 8003))

        return {
            "math": {
                "url": f"http://localhost:{math_port}/mcp/",
                "transport": "streamable_http",
            },
            "search": {
                "url": f"http://localhost:{search_port}/mcp/",
                "transport": "streamable_http",
            },
            "trade": {
                "url": f"http://localhost:{trade_port}/mcp/",
                "transport": "streamable_http",
            },
            "price": {
                "url": f"http://localhost:{price_port}/mcp/",
                "transport": "streamable_http",
            },
        }

    async def initialize(self) -> None:
        """Async initialization: connect to MCP servers and create LLM model.

        Must be called before running any trading sessions. Establishes
        connections to all MCP tool servers and validates the LLM API key.
        """
        logger.info("Initializing agent: %s (model: %s)", self.signature, self.basemodel)

        # Connect to MCP tool servers
        self.client = MultiServerMCPClient(self.mcp_config)
        self.tools = await self.client.get_tools()
        logger.info("Loaded %d MCP tools", len(self.tools))

        # Create LLM model
        model_name = self.basemodel
        if "/" in model_name:
            model_name = model_name.split("/", 1)[1]

        is_deepseek = "deepseek" in self.basemodel.lower()
        model_class = DeepSeekChatOpenAI if is_deepseek else ChatOpenAI

        model_kwargs: Dict[str, Any] = {"model": model_name}
        if self.openai_api_key:
            model_kwargs["api_key"] = self.openai_api_key
        if self.openai_base_url:
            model_kwargs["base_url"] = self.openai_base_url

        self.model = model_class(**model_kwargs)
        logger.info("LLM model initialized: %s", model_name)

    def _setup_logging(self, today_date: str) -> Path:
        """Create log directory and return log file path for a trading day.

        Args:
            today_date: Current trading date.

        Returns:
            Path to the log.jsonl file.
        """
        log_dir = Path(self.log_path) / self.signature / "log" / today_date
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir / "log.jsonl"

    def _log_message(self, log_file: Path, messages: dict) -> None:
        """Append a message record to the trading day log.

        Args:
            log_file: Path to log.jsonl.
            messages: Dict to log as a JSON line.
        """
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(messages, default=str) + "\n")

    async def _ainvoke_with_retry(self, agent: Any, message: list) -> Any:
        """Call the LLM agent with exponential backoff retry.

        Args:
            agent: LangChain agent executor.
            message: List of message dicts for the agent.

        Returns:
            Agent response dict.

        Raises:
            Exception: If all retries are exhausted.
        """
        for attempt in range(self.max_retries):
            try:
                response = await agent.ainvoke(
                    {"messages": message},
                    {"recursion_limit": 100},
                )
                return response
            except Exception as exc:
                delay = self.base_delay * (attempt + 1)
                logger.warning(
                    "Agent call failed (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1, self.max_retries, exc, delay,
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(delay)
                else:
                    raise

    async def run_trading_session(self, today_date: str) -> None:
        """Execute one day's trading session.

        Creates a fresh agent with the day's system prompt, then iterates
        through the multi-step reasoning loop until the agent emits the
        STOP_SIGNAL or the maximum step count is reached.

        Args:
            today_date: Trading date in YYYY-MM-DD format.
        """
        log_file = self._setup_logging(today_date)
        logger.info("=== Trading Session: %s [%s] ===", today_date, self.signature)

        # Generate context-rich system prompt
        system_prompt = get_agent_system_prompt(
            today_date, self.signature, self.market, self.stock_symbols
        )

        # Create agent for this session
        from langchain.agents import create_react_agent

        agent = create_react_agent(self.model, self.tools)

        # Initial user query
        messages = [{"role": "user", "content": f"Please analyze and update today's ({today_date}) positions."}]

        # Multi-step reasoning loop
        for step in range(self.max_steps):
            logger.info("Step %d/%d", step + 1, self.max_steps)

            try:
                response = await self._ainvoke_with_retry(agent, messages)
            except Exception as exc:
                logger.error("Agent failed after retries: %s", exc)
                break

            # Extract agent's final response
            agent_response = extract_conversation(response, "final")
            self._log_message(log_file, {"step": step + 1, "response": agent_response})

            # Check for completion signal
            if STOP_SIGNAL in agent_response:
                logger.info("Agent signaled completion at step %d", step + 1)
                break

            # Extract tool results and continue conversation
            tool_msgs = extract_tool_messages(response)
            if tool_msgs:
                tool_content = "\n".join(
                    str(getattr(m, "content", m.get("content", "")))
                    for m in tool_msgs
                )
                messages.append({"role": "user", "content": f"Tool results:\n{tool_content}"})
            else:
                # No tools called and no stop signal — nudge the agent
                messages.append({
                    "role": "user",
                    "content": "Please continue your analysis or signal completion.",
                })

        # Handle trading outcome
        await self._handle_trading_result(today_date)

    async def _handle_trading_result(self, today_date: str) -> None:
        """Process the result of a trading session.

        Checks whether any trades were executed (via the IF_TRADE flag).
        If no trades occurred, records a no-trade entry. Resets the flag.

        Args:
            today_date: Trading date.
        """
        if_trade = get_config_value("IF_TRADE", False)

        if if_trade:
            logger.info("Trades were executed on %s", today_date)
            write_config_value("IF_TRADE", False)
        else:
            logger.info("No trades on %s — recording no-trade", today_date)
            add_no_trade_record(today_date, self.signature, self.log_path)
            write_config_value("IF_TRADE", False)

    def register_agent(self) -> None:
        """Initialize the agent's position file with starting cash.

        Creates the initial position record in position.jsonl with all
        cash and no stock holdings. Should be called once before the
        first trading session.
        """
        position_dir = Path(self.log_path) / self.signature / "position"
        position_dir.mkdir(parents=True, exist_ok=True)
        position_file = position_dir / "position.jsonl"

        if position_file.exists():
            logger.info("Position file already exists for %s", self.signature)
            return

        initial_record = {
            "date": self.init_date,
            "id": 0,
            "this_action": {"action": "init"},
            "positions": {"CASH": self.initial_cash},
        }

        with open(position_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(initial_record) + "\n")

        logger.info(
            "Registered agent %s with $%.2f on %s",
            self.signature, self.initial_cash, self.init_date,
        )

    def get_trading_dates(self, init_date: str, end_date: str) -> List[str]:
        """Get valid trading dates within the specified range.

        Filters dates to only those that have price data in merged.jsonl,
        effectively skipping weekends and holidays.

        Args:
            init_date: Start date (YYYY-MM-DD).
            end_date: End date (YYYY-MM-DD).

        Returns:
            Sorted list of valid trading date strings.
        """
        from src.tools.price_tools import get_all_trading_days

        all_days = get_all_trading_days(self.market)
        filtered = [d for d in all_days if init_date <= d <= end_date]
        logger.info(
            "Trading dates: %d days from %s to %s",
            len(filtered), init_date, end_date,
        )
        return filtered

    async def run_with_retry(self, today_date: str) -> None:
        """Run a trading session with top-level error handling.

        Args:
            today_date: Trading date.
        """
        try:
            await self.run_trading_session(today_date)
        except Exception as exc:
            logger.error("Session failed for %s: %s", today_date, exc)

    async def run_date_range(self, init_date: str, end_date: str) -> None:
        """Execute trading sessions for all valid dates in a range.

        Args:
            init_date: Start date (YYYY-MM-DD).
            end_date: End date (YYYY-MM-DD).
        """
        trading_dates = self.get_trading_dates(init_date, end_date)

        for date in trading_dates:
            write_config_value("TODAY_DATE", date)
            await self.run_with_retry(date)

        logger.info("Completed all %d trading sessions", len(trading_dates))

    def get_position_summary(self) -> Dict[str, Any]:
        """Get a summary of the agent's final position.

        Returns:
            Dict with signature, latest date, positions, and total records.
        """
        position_file = Path(self.log_path) / self.signature / "position" / "position.jsonl"
        if not position_file.exists():
            return {"error": "No position file found"}

        records = []
        with open(position_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        if not records:
            return {"error": "No position records"}

        latest = records[-1]
        return {
            "signature": self.signature,
            "latest_date": latest.get("date"),
            "positions": latest.get("positions", {}),
            "total_records": len(records),
        }
