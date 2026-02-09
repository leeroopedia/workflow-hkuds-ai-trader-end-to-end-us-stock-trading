"""MCP tool server providing basic arithmetic operations.

The trading agent uses these tools for portfolio calculations
(e.g., computing total cost, remaining cash, position sizing).

Usage:
    python -m src.mcp_servers.tool_math
"""

import os
import sys

from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Math")


@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers together.

    Args:
        a: First number.
        b: Second number.

    Returns:
        Sum of a and b.
    """
    return a + b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together.

    Args:
        a: First number.
        b: Second number.

    Returns:
        Product of a and b.
    """
    return a * b


if __name__ == "__main__":
    port = int(os.environ.get("MATH_HTTP_PORT", 8000))
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
