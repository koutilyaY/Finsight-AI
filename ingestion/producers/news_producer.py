"""
NewsProducer — polls NewsAPI /v2/everything every 5 minutes for financial
news, deduplicates by URL fingerprint, extracts mentioned ticker symbols,
and produces Avro-serialised NewsEvent records to raw.news.

Production upgrade path:
  - Replace in-memory _seen_urls with Redis SETEX (TTL = 24h)
  - Add RSS feed support (feedparser) for Bloomberg / Reuters
  - Push pagination state to Kafka consumer offsets or a state store
"""
import hashlib
import logging
import os
import re
import time
from datetime import datetime, timezone, timedelta
from typing import Any

import requests
from confluent_kafka.serialization import SerializationContext

from config.kafka_config import KafkaConfig
from config.topics import Topics
from producers.base_producer import BaseProducer, FETCH_ERRORS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# S&P 500 ticker set for mention extraction — load from DB / Redis in prod
# ---------------------------------------------------------------------------
_SP500 = {
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "NVDA", "META", "TSLA",
    "BRK.B", "JPM", "V", "MA", "WMT", "JNJ", "XOM", "PG", "CVX", "HD",
    "MRK", "ABBV", "BAC", "KO", "PEP", "AVGO", "COST", "TMO", "LLY",
    "MCD", "ACN", "CSCO", "ABT", "CRM", "NEE", "DHR", "WFC", "VZ",
    "ADBE", "DIS", "PM", "CMCSA", "TXN", "INTC", "AMD", "QCOM", "NFLX",
    "ORCL", "UNH", "GS", "MS", "BLK", "SPGI", "USB", "C", "GE", "CAT",
}

_FINANCIAL_QUERY = (
    'earnings OR revenue OR "stock market" OR "Federal Reserve" '
    'OR "interest rate" OR IPO OR merger OR acquisition OR "SEC filing" '
    'OR "quarterly results" OR inflation OR "hedge fund" OR "short selling"'
)


class NewsProducer(BaseProducer):
    """
    Polls NewsAPI every POLL_INTERVAL_SECONDS and produces to raw.news.

    Key design decisions:
    - PAGE_SIZE=100 is the NewsAPI max per request
    - We cap at MAX_PAGES=3 (300 articles) per cycle to stay within free tier
    - In-memory dedup set is fine for a single-process producer on short cycles
    """

    POLL_INTERVAL_SECONDS = 300    # 5 minutes
    PAGE_SIZE = 100
    MAX_PAGES = 3

    def __init__(self, config: KafkaConfig) -> None:
        schema_str = open("schemas/news_event.avsc").read()
        super().__init__(config, schema_str, Topics.RAW_NEWS)

        self._api_key: str = os.environ["NEWSAPI_KEY"]
        self._seen_urls: set[str] = set()   # Swap for Redis in prod
        self._session = requests.Session()
        self._session.headers.update({"X-Api-Key": self._api_key})

    # ------------------------------------------------------------------
    # BaseProducer interface
    # ------------------------------------------------------------------

    def _to_dict(self, obj: Any, ctx: SerializationContext) -> dict:
        return obj  # Events are already plain dicts

    def fetch_and_produce(self) -> int:
        """
        Fetch the latest financial news and produce to Kafka.
        Returns the total number of messages successfully queued.
        """
        produced = 0
        from_dt = (
            datetime.now(timezone.utc)
            - timedelta(seconds=self.POLL_INTERVAL_SECONDS + 60)  # 1-min overlap
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

        for page in range(1, self.MAX_PAGES + 1):
            articles = self._fetch_page(from_dt, page)
            if not articles:
                break

            for article in articles:
                url = article.get("url") or ""
                fp = self._fingerprint(url)

                if fp in self._seen_urls:
                    continue

                self._seen_urls.add(fp)
                event = self._build_event(article, fp)

                if self.produce(key=fp, value=event):
                    produced += 1

            # NewsAPI returns fewer than PAGE_SIZE on the last page
            if len(articles) < self.PAGE_SIZE:
                break

        # Prune dedup set to avoid unbounded growth (keep last 10K URLs)
        if len(self._seen_urls) > 10_000:
            self._seen_urls = set(list(self._seen_urls)[-5_000:])

        logger.info("NewsProducer cycle complete", extra={"produced": produced})
        return produced

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_page(self, from_dt: str, page: int) -> list[dict]:
        """
        Request one page from NewsAPI. Returns empty list on any error
        so the outer loop degrades gracefully without crashing.
        """
        try:
            resp = self._session.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": _FINANCIAL_QUERY,
                    "language": "en",
                    "sortBy": "publishedAt",
                    "from": from_dt,
                    "pageSize": self.PAGE_SIZE,
                    "page": page,
                },
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()

            if data.get("status") != "ok":
                logger.error(
                    "NewsAPI returned non-ok status",
                    extra={"message": data.get("message"), "page": page},
                )
                FETCH_ERRORS.labels(producer="NewsProducer", error_type="api_error").inc()
                return []

            return data.get("articles", [])

        except requests.Timeout:
            FETCH_ERRORS.labels(producer="NewsProducer", error_type="timeout").inc()
            logger.warning("NewsAPI request timed out", extra={"page": page})
            return []

        except requests.RequestException as exc:
            FETCH_ERRORS.labels(producer="NewsProducer", error_type="request_error").inc()
            logger.error("NewsAPI fetch failed", extra={"page": page, "error": str(exc)})
            return []

    def _build_event(self, article: dict, event_id: str) -> dict:
        """
        Map a raw NewsAPI article dict to our NewsEvent Avro schema.
        All truncation and null handling happens here — consumers see clean data.
        """
        content = article.get("content") or article.get("description") or ""
        title = article.get("title") or ""
        full_text = f"{title} {content}"

        return {
            "event_id": event_id,
            "source": (article.get("source") or {}).get("name") or "unknown",
            "title": title[:500],
            "content": content[:5_000],
            "url": article.get("url") or "",
            "published_at": self._parse_ts(article.get("publishedAt")),
            "author": article.get("author"),  # nullable
            "symbols": sorted(self._extract_symbols(full_text)),
            "sentiment_hint": None,   # Filled in Silver layer by FinBERT
            "ingested_at": int(time.time() * 1000),
            "schema_version": "1.0",
        }

    @staticmethod
    def _fingerprint(url: str) -> str:
        """16-char hex fingerprint — short enough for a Kafka key."""
        return hashlib.md5(url.encode()).hexdigest()[:16]

    @staticmethod
    def _extract_symbols(text: str) -> list[str]:
        """
        Regex search for known tickers surrounded by word boundaries.
        Fast enough for O(|SP500| * |text|) at this volume.
        Upgrade: build an Aho-Corasick automaton for 10K+ tickers.
        """
        found = []
        for ticker in _SP500:
            pattern = rf"\b{re.escape(ticker)}\b"
            if re.search(pattern, text, re.IGNORECASE):
                found.append(ticker)
        return found

    @staticmethod
    def _parse_ts(raw: str | None) -> int:
        """Parse ISO 8601 string to millisecond epoch. Fallback to now()."""
        if not raw:
            return int(time.time() * 1000)
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return int(dt.timestamp() * 1000)
        except (ValueError, AttributeError):
            return int(time.time() * 1000)

    # ------------------------------------------------------------------
    # Long-lived service entry point
    # ------------------------------------------------------------------

    def run_loop(self) -> None:
        """
        Blocking polling loop. Run this as a Docker container or K8s pod.
        Exits on KeyboardInterrupt (SIGINT) or SIGTERM via main.py handler.
        """
        logger.info(
            "NewsProducer starting poll loop",
            extra={"interval_s": self.POLL_INTERVAL_SECONDS},
        )
        while True:
            loop_start = time.monotonic()
            try:
                self.fetch_and_produce()
            except Exception as exc:  # pylint: disable=broad-except
                logger.exception("Unhandled error in NewsProducer loop: %s", exc)

            elapsed = time.monotonic() - loop_start
            sleep_for = max(0.0, self.POLL_INTERVAL_SECONDS - elapsed)
            logger.debug("Sleeping %.1fs until next poll", sleep_for)
            time.sleep(sleep_for)
