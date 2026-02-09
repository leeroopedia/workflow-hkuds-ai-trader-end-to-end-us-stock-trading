#!/usr/bin/env bash
# End-to-end pipeline orchestration script.
#
# Usage:
#   ./scripts/run_pipeline.sh
#   ./scripts/run_pipeline.sh config/default_config.json
#
# Environment variables:
#   ALPHAADVANTAGE_API_KEY  - Required for data fetching
#   OPENAI_API_KEY          - Required for LLM agent

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

CONFIG="${1:-config/default_config.json}"

echo "=== AI-Trader End-to-End Pipeline ==="
echo "Config: $CONFIG"
echo ""

# Step 1: Fetch price data
echo "[Step 1/6] Fetching price data from Alpha Vantage..."
python -m src.data.fetch_prices --output-dir ./data

# Step 2: Merge into JSONL
echo "[Step 2/6] Merging price data into JSONL..."
python -m src.data.merge_jsonl --data-dir ./data --output ./data/merged.jsonl

# Step 3: Start MCP services
echo "[Step 3/6] Starting MCP tool servers..."
python -m src.mcp_servers.service_manager --no-keep-alive &
MCP_PID=$!
sleep 3

# Steps 4-6: Run agent
echo "[Steps 4-6/6] Running trading agent..."
python scripts/run_pipeline.py --config "$CONFIG" --skip-fetch --skip-merge --skip-mcp

# Cleanup
echo "Stopping MCP services..."
kill $MCP_PID 2>/dev/null || true
wait $MCP_PID 2>/dev/null || true

echo ""
echo "=== Pipeline Complete ==="
