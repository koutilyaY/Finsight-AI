"""
main.py — FinSight AI Ingestion Service entrypoint.

Starts all four producers as daemon threads with:
  - Structured JSON logging (compatible with CloudWatch / Datadog)
  - Prometheus /metrics server on port 8000
  - Graceful SIGTERM / SIGINT shutdown
  - Per-producer liveness tracking for /ready endpoint

Environment variables (required):
  NEWSAPI_KEY          — NewsAPI.org key
  ALPHA_VANTAGE_KEY    — Alpha Vantage key
  KAFKA_BOOTSTRAP_SERVERS — e.g. localhost:9092
  SCHEMA_REGISTRY_URL  — e.g. http://localhost:8081

Optional:
  SEC_USER_AGENT       — e.g. "YourName your@email.com" (EDGAR fair-use)
  WHISPER_MODEL        — tiny | base | small | medium | large-v3 (default: base)
  LOG_LEVEL            — DEBUG | INFO | WARNING (default: INFO)
  METRICS_PORT         — Prometheus port (default: 8000)
"""
import logging
import logging.config
import os
import signal
import sys
import threading
import time

from config.kafka_config import KafkaConfig
from monitoring.metrics import start_metrics_server, set_ready, report_producer_health
from producers.news_producer import NewsProducer
from producers.sec_producer import SecFilingProducer
from producers.market_producer import MarketTickProducer
from producers.earnings_producer import EarningsTranscriptProducer

# ---------------------------------------------------------------------------
# Structured JSON logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

logging.config.dictConfig({
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {
            "()": "pythonjsonlogger.jsonlogger.JsonFormatter",
            "format": "%(asctime)s %(levelname)s %(name)s %(message)s",
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "json",
            "stream": "ext://sys.stdout",
        }
    },
    "root": {"level": LOG_LEVEL, "handlers": ["console"]},
})

logger = logging.getLogger("finsight.ingestion")

# ---------------------------------------------------------------------------
# Shutdown coordination
# ---------------------------------------------------------------------------
_shutdown = threading.Event()


def _handle_signal(signum: int, _frame) -> None:
    logger.info("Shutdown signal received", extra={"signal": signum})
    _shutdown.set()


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


# ---------------------------------------------------------------------------
# Producer thread wrapper
# ---------------------------------------------------------------------------

def _run_producer(name: str, run_loop_fn, on_error=None) -> None:
    """
    Wraps a producer's run_loop in a try/except.
    Reports health to the /ready endpoint.
    Calls on_error on failure so the main thread can react.
    """
    try:
        report_producer_health(name, True)
        run_loop_fn()
    except Exception as exc:  # pylint: disable=broad-except
        logger.critical("Producer crashed", extra={"producer": name, "error": str(exc)},
                        exc_info=True)
        report_producer_health(name, False)
        if on_error:
            on_error(name, exc)


# ---------------------------------------------------------------------------
# Environment validation
# ---------------------------------------------------------------------------

def _validate_env() -> None:
    required = ["NEWSAPI_KEY", "ALPHA_VANTAGE_KEY",
                "KAFKA_BOOTSTRAP_SERVERS", "SCHEMA_REGISTRY_URL"]
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        logger.critical("Missing required environment variables",
                        extra={"missing": missing})
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("FinSight Ingestion Service starting")
    _validate_env()

    # Start Prometheus metrics server first so k8s can probe it
    metrics_port = int(os.environ.get("METRICS_PORT", "8000"))
    start_metrics_server(port=metrics_port)

    config = KafkaConfig()

    # Instantiate producers
    producers = {
        "NewsProducer":               NewsProducer(config),
        "SecFilingProducer":          SecFilingProducer(config),
        "MarketTickProducer":         MarketTickProducer(config),
        "EarningsTranscriptProducer": EarningsTranscriptProducer(config),
    }

    failed_producers: list[str] = []

    def on_error(name: str, _exc) -> None:
        failed_producers.append(name)
        # If all producers fail, trigger shutdown
        if len(failed_producers) == len(producers):
            logger.critical("All producers failed — shutting down")
            _shutdown.set()

    # Start each producer in its own daemon thread
    threads = []
    for name, producer in producers.items():
        t = threading.Thread(
            target=_run_producer,
            args=(name, producer.run_loop, on_error),
            name=name,
            daemon=True,
        )
        t.start()
        threads.append(t)
        logger.info("Producer thread started", extra={"producer": name})

    # Signal readiness (all threads started)
    set_ready(True)
    logger.info(
        "All producers running",
        extra={"producers": list(producers.keys()), "metrics_port": metrics_port},
    )

    # Block main thread until shutdown is signalled
    _shutdown.wait()

    logger.info("Shutting down — flushing producers")
    for producer in producers.values():
        try:
            producer.flush(timeout=15.0)
        except Exception:  # pylint: disable=broad-except
            pass

    logger.info("FinSight Ingestion Service stopped")
    sys.exit(0 if not failed_producers else 1)


if __name__ == "__main__":
    main()
