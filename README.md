# AI-Trader: End-to-End US Stock Trading

> LLM-powered autonomous trading agent that backtests NASDAQ-100 strategies using the Model Context Protocol (MCP) tool framework.

## Overview

### What is this?

AI-Trader is an autonomous stock trading system where a Large Language Model (LLM) acts as a portfolio manager. It fetches real historical price data, reasons about market conditions using tool calls (price lookup, news search, arithmetic), and makes buy/sell decisions across NASDAQ-100 stocks over a configurable date range. The entire backtest runs without human intervention.

### Why use this?

Traditional backtesting frameworks require you to write explicit trading rules. AI-Trader instead delegates decision-making to an LLM, which can incorporate qualitative reasoning, news sentiment, and multi-factor analysis — capabilities that are difficult to express in rule-based systems. This makes it useful for:

- Evaluating how well different LLMs perform as autonomous traders
- Prototyping trading strategies described in natural language
- Researching LLM reasoning capabilities in financial decision-making

### When to use this?

Use this workflow when you want to:

- Backtest an LLM's trading ability on US equities with real price data
- Compare multiple LLM models (GPT-4o, Claude, DeepSeek, etc.) head-to-head
- Study how autonomous agents interact with financial tools
- Prototype a trading strategy without writing explicit rules

**Example use cases:**
- Run a 3-week backtest of GPT-4o trading NASDAQ-100 stocks with $10,000
- Compare Claude vs. DeepSeek vs. GPT-4o on the same market conditions
- Analyze daily reasoning logs to understand an LLM's trading rationale

---

## Quick Start

### Prerequisites

- Python 3.10+
- An [Alpha Vantage API key](https://www.alphavantage.co/support/#api-key) (free tier works)
- An OpenAI-compatible LLM API key (OpenAI, Anthropic via proxy, DeepSeek, etc.)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-hkuds-ai-trader-end-to-end-us-stock-trading.git
cd workflow-hkuds-ai-trader-end-to-end-us-stock-trading
pip install -r requirements.txt
```

### Environment Setup

```bash
cp .env.example .env
# Edit .env with your API keys:
#   ALPHAADVANTAGE_API_KEY=your_alpha_vantage_key
#   OPENAI_API_KEY=your_openai_key
```

### Basic Usage

Run the full pipeline (fetch data, merge, start tools, run agent):

```bash
python scripts/run_pipeline.py --config config/default_config.json
```

Or skip data fetching if you already have price data:

```bash
python scripts/run_pipeline.py --config config/default_config.json --skip-fetch
```

---

## Project Structure

```
workflow-hkuds-ai-trader-end-to-end-us-stock-trading/
├── README.md
├── requirements.txt
├── .env.example                          # Template for environment variables
├── .gitignore
├── config/
│   └── default_config.json               # Agent, model, and date range config
├── src/
│   ├── __init__.py
│   ├── data/                             # Data acquisition and preprocessing
│   │   ├── __init__.py
│   │   ├── symbols.py                    # NASDAQ-100 symbol list
│   │   ├── fetch_prices.py               # Alpha Vantage price fetcher
│   │   └── merge_jsonl.py                # JSONL merger with anti-look-ahead
│   ├── agent/                            # Trading agent implementation
│   │   ├── __init__.py
│   │   └── base_agent.py                 # Core LangChain + MCP agent
│   ├── prompts/                          # LLM system prompt generation
│   │   ├── __init__.py
│   │   └── agent_prompt.py               # Dynamic prompt with live prices
│   ├── tools/                            # Shared utilities
│   │   ├── __init__.py
│   │   ├── general_tools.py              # Runtime config and conversation parsing
│   │   ├── price_tools.py                # Price lookups and position management
│   │   └── calculate_metrics.py          # Financial performance metrics
│   └── mcp_servers/                      # MCP tool server implementations
│       ├── __init__.py
│       ├── service_manager.py            # Lifecycle manager for all servers
│       ├── tool_math.py                  # Arithmetic operations (port 8000)
│       ├── tool_news.py                  # News/sentiment search (port 8001)
│       ├── tool_trade.py                 # Buy/sell execution (port 8002)
│       └── tool_get_price_local.py       # Historical price lookup (port 8003)
└── scripts/
    ├── run_pipeline.py                   # Python entry point (full pipeline)
    ├── run_pipeline.sh                   # Shell script entry point
    └── evaluate.py                       # Post-run metrics calculation
```

**Why this structure?**

This workflow combines data engineering (fetch + merge), microservices (MCP tool servers), and an AI agent. The structure groups code by responsibility: `src/data/` for the ETL pipeline, `src/agent/` for LangChain orchestration, `src/mcp_servers/` for the tool microservices, and `src/tools/` for shared utilities. The `scripts/` directory provides clear entry points. This mirrors how production autonomous agent systems are typically organized — separating infrastructure (tools) from intelligence (agent) from data.

---

## Configuration

Edit `config/default_config.json` to customize the backtest:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `agent_type` | Agent class to use | `"BaseAgent"` |
| `market` | Market identifier | `"us"` |
| `date_range.init_date` | Backtest start date (YYYY-MM-DD) | `"2025-10-01"` |
| `date_range.end_date` | Backtest end date (YYYY-MM-DD) | `"2025-10-21"` |
| `models[].basemodel` | LLM model identifier | `"openai/gpt-4o"` |
| `models[].enabled` | Whether to run this model | `true` / `false` |
| `agent_config.max_steps` | Max reasoning steps per trading day | `30` |
| `agent_config.initial_cash` | Starting portfolio cash ($) | `10000.0` |
| `log_config.log_path` | Output directory for logs and positions | `"./data/agent_data"` |

### Multi-Model Configuration

Enable multiple models to compare performance:

```json
{
  "models": [
    {"name": "gpt-4o", "basemodel": "openai/gpt-4o", "signature": "gpt-4o", "enabled": true},
    {"name": "claude-3.5-sonnet", "basemodel": "anthropic/claude-3-5-sonnet-20241022", "signature": "claude-3.5-sonnet", "enabled": true},
    {"name": "deepseek-chat", "basemodel": "deepseek/deepseek-chat", "signature": "deepseek-chat", "enabled": true}
  ]
}
```

---

## Detailed Usage

### Step-by-Step Guide

**Step 1: Fetch Price Data**

Download OHLCV data for all NASDAQ-100 stocks from Alpha Vantage:

```bash
python -m src.data.fetch_prices --output-dir ./data
```

This creates one JSON file per stock (e.g., `data/daily_prices_AAPL.json`). The free API tier allows 5 calls/minute, so fetching all 100+ symbols takes about 20 minutes.

**Step 2: Merge into JSONL**

Consolidate individual files into a single `merged.jsonl`:

```bash
python -m src.data.merge_jsonl --data-dir ./data --output ./data/merged.jsonl
```

This renames fields (`open` -> `buy price`, `close` -> `sell price`) and masks the latest date's close price to prevent look-ahead bias.

**Step 3: Start MCP Tool Servers**

Launch all four tool servers the agent depends on:

```bash
python -m src.mcp_servers.service_manager
```

Services start on ports 8000-8003. The manager monitors health and logs output to `logs/`.

**Step 4-6: Run the Agent**

With MCP servers running, start the trading agent:

```bash
python scripts/run_pipeline.py --config config/default_config.json --skip-fetch --skip-merge --skip-mcp
```

The agent iterates through each trading day, making autonomous buy/sell decisions. Position updates are written to `data/agent_data/{signature}/position/position.jsonl`.

**Evaluate Results**

After the run completes, calculate performance metrics:

```bash
python scripts/evaluate.py data/agent_data/gpt-4o/position/position.jsonl --data-dir ./data
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `--skip-fetch` | Skip Alpha Vantage data download |
| `--skip-merge` | Skip JSONL merging step |
| `--skip-mcp` | Skip MCP server startup (if already running) |
| `INIT_DATE` / `END_DATE` | Override config date range via environment variables |

---

## Development

### Running Individual MCP Servers

For debugging, start servers individually:

```bash
python -m src.mcp_servers.tool_math         # Port 8000
python -m src.mcp_servers.tool_news         # Port 8001
python -m src.mcp_servers.tool_trade        # Port 8002
python -m src.mcp_servers.tool_get_price_local  # Port 8003
```

### Syntax Check

```bash
python -m py_compile src/data/fetch_prices.py
python -m py_compile src/agent/base_agent.py
python -m py_compile scripts/run_pipeline.py
```

---

## References

- [AI-Trader (HKUDS)](https://github.com/HKUDS/AI-Trader) — Original research implementation
- [Alpha Vantage API](https://www.alphavantage.co/documentation/) — Stock price data source
- [LangChain MCP Adapters](https://python.langchain.com/docs/integrations/tools/mcp/) — MCP tool integration for LangChain
- [Model Context Protocol](https://modelcontextprotocol.io/) — MCP specification

---

## License

This project is based on [AI-Trader by HKUDS](https://github.com/HKUDS/AI-Trader). Please refer to the original repository for licensing terms.
