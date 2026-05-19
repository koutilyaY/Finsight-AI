"""
MarketTickProducer — polls Alpha Vantage GLOBAL_QUOTE endpoint for the
watchlist every 60 seconds during market hours, producing MarketTick
Avro records to raw.market_ticks.

Partition strategy: key = symbol → same symbol always lands on same
partition, enabling stateful consumers (e.g. rolling average per symbol).

Alpha Vantage free tier: 25 requests/min, 500/day.
Upgrade path: Polygon.io WebSocket for true tick-by-tick streaming.
"""
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import requests
from confluent_kafka.serialization import SerializationContext

from config.kafka_config import KafkaConfig
from config.topics import Topics
from producers.base_producer import BaseProducer, FETCH_ERRORS

logger = logging.getLogger(__name__)

# Watchlist — keep this under Alpha Vantage's 25 req/min limit per cycle
WATCHLIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
    "JPM",  "V",    "MA",    "WMT",  "JNJ",  "XOM",  "PG",
    "CVX",  "HD",   "BAC",   "KO",   "PEP",  "AVGO",
]

# NYSE/NASDAQ market hours (UTC)
MARKET_OPEN_UTC_HOUR  = 13   # 9:00 AM ET
MARKET_CLOSE_UTC_HOUR = 20   # 4:00 PM ET


class MarketTickProducer(BaseProducer):
    """
    Polls Alpha Vantage once per symbol per cycle.
    Only polls during market hours Mon–Fri to save API quota.
    Produces to raw.market_ticks, keyed by symbol for partition locality.
    """

    POLL_INTERVAL_SECONDS = 60     # 1-minute resolution
    REQUEST_DELAY_S = 2.5          # 24 req/min → safely under 25/min limit

    def __init__(self, config: KafkaConfig) -> None:
        schema_str = open("schemas/market_tick.avsc").read()
        super().__init__(config, schema_str, Topics.RAW_MARKET_TICKS)

        self._api_key: str = os.environ["ALPHA_VANTAGE_KEY"]
        self._session = requests.Session()

    # ------------------------------------------------------------------
    # BaseProducer interface
    # ------------------------------------------------------------------

    def _to_dict(self, obj: Any, ctx: SerializationContext) -> dict:
        return obj

    def fetch_and_produce(self) -> int:
        if not self._is_market_hours():
            logger.debug("Outside market hours — skipping cycle")
            return 0

        produced = 0
        for symbol in WATCHLIST:
            tick = self._fetch_quote(symbol)
            if tick and self.produce(key=symbol, value=tick):
                produced += 1
            time.sleep(self.REQUEST_DELAY_S)

        logger.info("MarketTickProducer cycle complete", extra={"produced": produced})
        return produced

    # ------------------------------------------------------------------
    # Alpha Vantage interaction
    # ------------------------------------------------------------------

    def _fetch_quote(self, symbol: str) -> dict | None:
        """
        Fetch GLOBAL_QUOTE for one symbol.
        Returns a MarketTick dict or None on any error.
        """
        try:
            resp = self._session.get(
                "https://www.alphavantage.co/query",
                params={
                    "function": "GLOBAL_QUOTE",
                    "symbol": symbol,
                    "apikey": self._api_key,
                },
                timeout=8,
            )
            resp.raise_for_status()
            data = resp.json()

            quote = data.get("Global Quote", {})
            if not quote or "05. price" not in quote:
                logger.warning("Empty quote for symbol", extra={"symbol": symbol})
                FETCH_ERRORS.labels(producer="MarketTickProducer",
                                    error_type="empty_quote").inc()
                return None

            return self._build_tick(symbol, quote)

        except requests.Timeout:
            FETCH_ERRORS.labels(producer="MarketTickProducer", error_type="timeout").inc()
            logger.warning("Alpha Vantage timeout", extra={"symbol": symbol})
            return None

        except (requests.RequestException, KeyError, ValueError) as exc:
            FETCH_ERRORS.labels(producer="MarketTickProducer",
                                error_type="parse_error").inc()
            logger.error("Quote fetch failed",
                         extra={"symbol": symbol, "error": str(exc)})
            return None

    def _build_tick(self, symbol: str, q: dict) -> dict:
        """Map Alpha Vantage GLOBAL_QUOTE fields to our MarketTick Avro schema."""
        now_ms = int(time.time() * 1000)

        def _f(key: str) -> float:
            try:
                return float(q.get(key, 0) or 0)
            except (ValueError, TypeError):
                return 0.0

        def _i(key: str) -> int:
            try:
                return int(float(q.get(key, 0) or 0))
            except (ValueError, TypeError):
                return 0

        price      = _f("05. price")
        prev_close = _f("08. previous close")
        change_pct = ((price - prev_close) / prev_close * 100) if prev_close else 0.0

        # Alpha Vantage free tier doesn't provide bid/ask — use price ±0.01 as proxy
        # Upgrade: Polygon.io /v2/last/nbbo/{symbol} for real bid/ask
        return {
            "event_id":   str(uuid4()),
            "symbol":     symbol,
            "price":      price,
            "volume":     _i("06. volume"),
            "bid":        round(price - 0.01, 4),
            "ask":        round(price + 0.01, 4),
            "change_pct": round(change_pct, 4),
            "market_cap": None,    # Fetched separately from fundamentals endpoint
            "timestamp":  now_ms,
            "exchange":   "NASDAQ" if symbol in {"AAPL","MSFT","AMZN","GOOGL","META","NVDA"} else "NYSE",
            "ingested_at": now_ms,
        }

    # ------------------------------------------------------------------
    # Market hours gate
    # ------------------------------------------------------------------

    @staticmethod
    def _is_market_hours() -> bool:
        now = datetime.now(timezone.utc)
        if now.weekday() >= 5:   # Saturday=5, Sunday=6
            return False
        return MARKET_OPEN_UTC_HOUR <= now.hour < MARKET_CLOSE_UTC_HOUR

    # ------------------------------------------------------------------
    # Long-lived service entry point
    # ------------------------------------------------------------------

    def run_loop(self) -> None:
        logger.info("MarketTickProducer starting",
                    extra={"symbols": len(WATCHLIST),
                           "interval_s": self.POLL_INTERVAL_SECONDS})
        while True:
            loop_start = time.monotonic()
            try:
                self.fetch_and_produce()
            except Exception as exc:  # pylint: disable=broad-except
                logger.exception("Unhandled error in MarketTickProducer loop: %s", exc)
            elapsed = time.monotonic() - loop_start
            time.sleep(max(0.0, self.POLL_INTERVAL_SECONDS - elapsed))
