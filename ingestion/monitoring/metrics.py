"""
Observability for the ingestion layer.

Exposes:
  /metrics  →  Prometheus scrape endpoint (port 8000)
  /health   →  Kubernetes liveness probe (HTTP 200 = alive)
  /ready    →  Kubernetes readiness probe (HTTP 200 = producers running)

All finsight_* metrics are defined in base_producer.py and imported here
for documentation purposes. This module owns the HTTP server lifecycle.
"""
import json
import logging
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Callable

from prometheus_client import (
    generate_latest,
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    REGISTRY,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global readiness flag — set by main.py once all producers are running
# ---------------------------------------------------------------------------
_ready = False
_producer_health: dict[str, bool] = {}


def set_ready(value: bool = True) -> None:
    global _ready
    _ready = value


def report_producer_health(name: str, healthy: bool) -> None:
    _producer_health[name] = healthy


class _MetricsHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler for /metrics, /health, and /ready."""

    def do_GET(self) -> None:  # pylint: disable=invalid-name
        if self.path == "/metrics":
            data = generate_latest(REGISTRY)
            self._respond(200, CONTENT_TYPE_LATEST, data)

        elif self.path == "/health":
            # Always 200 while the process is alive
            self._respond(200, "application/json",
                          json.dumps({"status": "alive"}).encode())

        elif self.path == "/ready":
            if _ready:
                payload = {"status": "ready", "producers": _producer_health}
                self._respond(200, "application/json",
                              json.dumps(payload).encode())
            else:
                payload = {"status": "not_ready", "producers": _producer_health}
                self._respond(503, "application/json",
                              json.dumps(payload).encode())

        else:
            self._respond(404, "text/plain", b"Not found")

    def _respond(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        # Suppress default access log — Prometheus scrapes are noisy
        if "/metrics" not in str(args):
            logger.debug(fmt, *args)


def start_metrics_server(port: int = 8000) -> None:
    """
    Start the Prometheus metrics HTTP server in a daemon thread.
    Call this once from main.py before starting producers.
    """
    server = HTTPServer(("0.0.0.0", port), _MetricsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Metrics server started", extra={"port": port,
                "endpoints": ["/metrics", "/health", "/ready"]})
