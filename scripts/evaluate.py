#!/usr/bin/env python3
"""Evaluate trading performance from position logs.

Calculates financial metrics (CR, Sharpe, Sortino, MDD, etc.) from
a position.jsonl file produced by the trading agent.

Usage:
    python scripts/evaluate.py data/agent_data/gpt-4o/position/position.jsonl
    python scripts/evaluate.py data/agent_data/gpt-4o/position/position.jsonl --verbose
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools.calculate_metrics import main

if __name__ == "__main__":
    main()
