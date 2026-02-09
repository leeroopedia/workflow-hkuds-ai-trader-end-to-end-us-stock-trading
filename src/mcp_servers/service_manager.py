"""MCP service lifecycle manager.

Manages the startup, health monitoring, and shutdown of all MCP tool
servers required by the trading agent. Each server runs as an
independent subprocess.

Usage:
    python -m src.mcp_servers.service_manager
    python -m src.mcp_servers.service_manager --no-keep-alive
"""

import argparse
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# Directory containing the MCP server scripts
SERVERS_DIR = Path(__file__).parent


class MCPServiceManager:
    """Manages lifecycle of MCP tool server subprocesses.

    Handles starting, health checking, and graceful shutdown of the
    five tool servers: math, news/search, trade, price lookup, and
    crypto trade.

    Attributes:
        services: Dict mapping service ID to its config.
        processes: Dict mapping service ID to its subprocess.
    """

    def __init__(self) -> None:
        self.services: Dict[str, dict] = {
            "math": {
                "script": str(SERVERS_DIR / "tool_math.py"),
                "port": int(os.environ.get("MATH_HTTP_PORT", 8000)),
                "name": "Math Tools",
            },
            "search": {
                "script": str(SERVERS_DIR / "tool_news.py"),
                "port": int(os.environ.get("SEARCH_HTTP_PORT", 8001)),
                "name": "Market News",
            },
            "trade": {
                "script": str(SERVERS_DIR / "tool_trade.py"),
                "port": int(os.environ.get("TRADE_HTTP_PORT", 8002)),
                "name": "Trade Tools",
            },
            "price": {
                "script": str(SERVERS_DIR / "tool_get_price_local.py"),
                "port": int(os.environ.get("GETPRICE_HTTP_PORT", 8003)),
                "name": "Local Prices",
            },
        }
        self.processes: Dict[str, subprocess.Popen] = {}

    def is_port_available(self, port: int) -> bool:
        """Check if a TCP port is available (not in use).

        Args:
            port: Port number to check.

        Returns:
            True if the port is free.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("", port))
                return True
            except OSError:
                return False

    def check_port_conflicts(self) -> bool:
        """Check for port conflicts across all configured services.

        Returns:
            True if all ports are available, False if conflicts exist.
        """
        conflicts = []
        for service_id, config in self.services.items():
            port = config["port"]
            if not self.is_port_available(port):
                conflicts.append(f"  {config['name']} (port {port})")

        if conflicts:
            logger.warning("Port conflicts detected:\n%s", "\n".join(conflicts))
            return False
        return True

    def start_service(self, service_id: str) -> bool:
        """Start a single MCP service as a subprocess.

        Args:
            service_id: Service identifier (e.g., "math", "trade").

        Returns:
            True if the service started successfully.
        """
        config = self.services.get(service_id)
        if not config:
            logger.error("Unknown service: %s", service_id)
            return False

        script = config["script"]
        port = config["port"]

        # Create logs directory
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / f"{service_id}.log"

        env = os.environ.copy()
        logger.info("Starting %s on port %d...", config["name"], port)

        try:
            with open(log_file, "w") as lf:
                proc = subprocess.Popen(
                    [sys.executable, script],
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            self.processes[service_id] = proc
            return True
        except Exception as exc:
            logger.error("Failed to start %s: %s", config["name"], exc)
            return False

    def check_service_health(self, service_id: str) -> bool:
        """Check if a service process is still running and its port is open.

        Args:
            service_id: Service identifier.

        Returns:
            True if the service appears healthy.
        """
        proc = self.processes.get(service_id)
        if proc is None or proc.poll() is not None:
            return False

        port = self.services[service_id]["port"]
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(2)
            try:
                sock.connect(("localhost", port))
                return True
            except (ConnectionRefusedError, OSError):
                return False

    def start_all_services(self) -> bool:
        """Start all configured MCP services.

        Returns:
            True if all services started successfully.
        """
        if not self.check_port_conflicts():
            logger.error("Resolve port conflicts before starting services.")
            return False

        all_ok = True
        for service_id in self.services:
            if not self.start_service(service_id):
                all_ok = False

        # Wait for services to initialize
        time.sleep(3)

        # Health check
        for service_id, config in self.services.items():
            healthy = self.check_service_health(service_id)
            status = "OK" if healthy else "FAILED"
            logger.info("  %s: %s (port %d)", config["name"], status, config["port"])
            if not healthy:
                all_ok = False

        return all_ok

    def keep_alive(self) -> None:
        """Monitor services and keep the manager running until interrupted.

        Checks service health every 30 seconds and logs warnings for
        any services that have stopped.
        """
        logger.info("Service manager entering keep-alive mode (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(30)
                for service_id, config in self.services.items():
                    if not self.check_service_health(service_id):
                        logger.warning("%s appears to be down!", config["name"])
        except KeyboardInterrupt:
            logger.info("Received interrupt signal")

    def stop_all_services(self) -> None:
        """Gracefully stop all running MCP services."""
        logger.info("Stopping all MCP services...")
        for service_id, proc in self.processes.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                logger.info("  Stopped %s", self.services[service_id]["name"])

    def status(self) -> Dict[str, str]:
        """Get the current status of all services.

        Returns:
            Dict mapping service name to status string.
        """
        result = {}
        for service_id, config in self.services.items():
            if self.check_service_health(service_id):
                result[config["name"]] = f"Running (port {config['port']})"
            else:
                result[config["name"]] = "Stopped"
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage MCP tool server lifecycle.")
    parser.add_argument(
        "--no-keep-alive",
        action="store_true",
        help="Start services and exit (don't monitor).",
    )
    args = parser.parse_args()

    manager = MCPServiceManager()

    def signal_handler(sig, frame):
        manager.stop_all_services()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if not manager.start_all_services():
        logger.error("Some services failed to start. Check logs/ directory.")
        manager.stop_all_services()
        sys.exit(1)

    logger.info("All MCP services started successfully.")

    if not args.no_keep_alive:
        manager.keep_alive()
        manager.stop_all_services()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    main()
