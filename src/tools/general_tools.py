"""General utility tools for runtime configuration and conversation extraction.

Provides a shared runtime configuration system (JSON-based) that allows
the agent, MCP tools, and orchestrator to exchange state like current date,
trade flags, and position file paths.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def _resolve_runtime_env_path() -> Path:
    """Resolve the path to the shared runtime environment JSON file.

    Reads RUNTIME_ENV_PATH from .env or environment, falling back
    to data/.runtime_env.json.

    Returns:
        Path to the runtime config file.
    """
    env_path = os.environ.get("RUNTIME_ENV_PATH", "data/.runtime_env.json")
    path = Path(env_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_runtime_env() -> dict:
    """Load the runtime environment JSON file.

    Returns:
        Dict of runtime config values, or empty dict if file is missing.
    """
    path = _resolve_runtime_env_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as exc:
        logger.warning("Failed to load runtime env from %s: %s", path, exc)
        return {}


def get_config_value(key: str, default: Any = None) -> Any:
    """Get a configuration value from runtime env or environment variables.

    Priority: runtime env JSON > environment variables > default.

    Args:
        key: Configuration key to look up.
        default: Fallback value if key is not found.

    Returns:
        The configuration value.
    """
    runtime = _load_runtime_env()
    if key in runtime:
        return runtime[key]
    return os.environ.get(key, default)


def write_config_value(key: str, value: Any) -> None:
    """Write a configuration value to the shared runtime env file.

    Merges with existing values and writes back as pretty-printed JSON.

    Args:
        key: Configuration key.
        value: Value to store.
    """
    path = _resolve_runtime_env_path()
    data = _load_runtime_env()
    data[key] = value

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    logger.debug("Wrote config: %s = %s", key, value)


def extract_conversation(conversation: dict, output_type: str = "final") -> str:
    """Extract text content from a LangChain agent response.

    Args:
        conversation: Agent response dict with "messages" key.
        output_type: "final" for last assistant message, "all" for full transcript.

    Returns:
        Extracted text content.
    """
    messages = conversation.get("messages", [])
    if not messages:
        return ""

    if output_type == "all":
        parts = []
        for msg in messages:
            content = _get_message_content(msg)
            if content:
                parts.append(content)
        return "\n".join(parts)

    # output_type == "final": find last assistant message with finish_reason=="stop"
    for msg in reversed(messages):
        role = _get_message_role(msg)
        if role == "assistant":
            content = _get_message_content(msg)
            if content:
                return content

    return ""


def extract_tool_messages(conversation: dict) -> List[dict]:
    """Extract tool result messages from a LangChain agent response.

    Identifies messages that are tool call results (have tool_call_id
    or name field indicating a tool response).

    Args:
        conversation: Agent response dict with "messages" key.

    Returns:
        List of tool message dicts.
    """
    messages = conversation.get("messages", [])
    tool_msgs = []

    for msg in messages:
        if hasattr(msg, "tool_call_id") or (isinstance(msg, dict) and "tool_call_id" in msg):
            tool_msgs.append(msg)
        elif hasattr(msg, "type") and getattr(msg, "type", None) == "tool":
            tool_msgs.append(msg)

    return tool_msgs


def extract_first_tool_message_content(conversation: dict) -> Optional[str]:
    """Get the content of the first tool message in a conversation.

    Args:
        conversation: Agent response dict with "messages" key.

    Returns:
        Content string of the first tool message, or None.
    """
    tool_msgs = extract_tool_messages(conversation)
    if tool_msgs:
        return _get_message_content(tool_msgs[0])
    return None


def _get_message_content(msg) -> str:
    """Extract content from a message (dict or object)."""
    if isinstance(msg, dict):
        return str(msg.get("content", ""))
    return str(getattr(msg, "content", ""))


def _get_message_role(msg) -> str:
    """Extract role from a message (dict or object)."""
    if isinstance(msg, dict):
        return msg.get("role", msg.get("type", ""))
    role = getattr(msg, "role", None) or getattr(msg, "type", "")
    return str(role)
