"""
SecFilingProducer — polls SEC EDGAR's EDGAR Full-Text Search API for new
10-K, 10-Q, and 8-K filings from the S&P 500 watchlist.

EDGAR public API has no auth requirement and no rate limit stated, but
Sec.gov robots.txt asks for max 10 requests/second — we stay well under.

Data contract: produces SecFiling records (metadata only) to raw.sec_filings.
Downstream: PySpark Silver job fetches the full document text async.
"""
import logging
import os
import time
from datetime import datetime, timezone, timedelta
from typing import Any

import requests
from confluent_kafka.serialization import SerializationContext

from config.kafka_config import KafkaConfig
from config.topics import Topics
from producers.base_producer import BaseProducer, FETCH_ERRORS

logger = logging.getLogger(__name__)

# Watchlist: top 50 S&P 500 companies by market cap (CIK → ticker mapping)
# In prod, load this from a PostgreSQL table maintained by a separate job
CIK_TO_TICKER: dict[str, str] = {
    "0000320193": "AAPL",
    "0000789019": "MSFT",
    "0001652044": "GOOGL",
    "0001018724": "AMZN",
    "0001045810": "NVDA",
    "0001326801": "META",
    "0001318605": "TSLA",
    "0000831001": "JPM",
    "0001403161": "V",
    "0001039399": "MA",
    "0000104169": "WMT",
    "0000200406": "JNJ",
    "0000034088": "XOM",
    "0000080424": "PG",
    "0000093410": "CVX",
    "0000354950": "HD",
    "0000310158": "MRK",
    "0001551152": "ABBV",
    "0000070858": "BAC",
    "0000021344": "KO",
}

FORM_TYPES = ("10-K", "10-Q", "8-K")  # Annual, quarterly, material events
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_BASE_URL = "https://www.sec.gov/Archives/edgar/data"


class SecFilingProducer(BaseProducer):
    """
    Polls EDGAR submissions API once per hour per company in the watchlist.
    Only produces filings newer than the last-seen accession number.

    State management:
    - In-memory _seen_accessions dict (production: persist to Redis or DynamoDB)
    - Accession number is the natural idempotency key
    """

    POLL_INTERVAL_SECONDS = 3_600   # 1 hour — filings are infrequent
    REQUEST_DELAY_S = 0.2           # 5 req/s to respect EDGAR fair-use policy

    def __init__(self, config: KafkaConfig) -> None:
        schema_str = open("schemas/sec_filing.avsc").read()
        super().__init__(config, schema_str, Topics.RAW_SEC_FILINGS)

        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": os.environ.get(
                "SEC_USER_AGENT",
                "FinSightAI contact@finsight.ai"   # Required by EDGAR fair-use
            ),
            "Accept-Encoding": "gzip, deflate",
        })
        # {cik: set_of_accession_numbers} — replace with Redis SADD in prod
        self._seen: dict[str, set[str]] = {cik: set() for cik in CIK_TO_TICKER}

    # ------------------------------------------------------------------
    # BaseProducer interface
    # ------------------------------------------------------------------

    def _to_dict(self, obj: Any, ctx: SerializationContext) -> dict:
        return obj

    def fetch_and_produce(self) -> int:
        """Iterate over the watchlist and produce any new filings."""
        produced = 0
        for cik, ticker in CIK_TO_TICKER.items():
            try:
                new_filings = self._fetch_recent_filings(cik, ticker)
                for filing in new_filings:
                    if self.produce(key=filing["event_id"], value=filing):
                        produced += 1
            except Exception as exc:  # pylint: disable=broad-except
                FETCH_ERRORS.labels(producer="SecFilingProducer", error_type="unexpected").inc()
                logger.exception("Error fetching filings for CIK=%s ticker=%s: %s",
                                 cik, ticker, exc)
            time.sleep(self.REQUEST_DELAY_S)  # Polite pacing

        logger.info("SecFilingProducer cycle complete", extra={"produced": produced})
        return produced

    # ------------------------------------------------------------------
    # EDGAR API interaction
    # ------------------------------------------------------------------

    def _fetch_recent_filings(self, cik: str, ticker: str) -> list[dict]:
        """
        Fetch the EDGAR submissions JSON for a company and return new
        filings we haven't seen before (within the target form types).
        """
        url = EDGAR_SUBMISSIONS_URL.format(cik=cik.lstrip("0"))
        try:
            resp = self._session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            FETCH_ERRORS.labels(producer="SecFilingProducer", error_type="http").inc()
            logger.error("EDGAR request failed", extra={"cik": cik, "error": str(exc)})
            return []

        company_name = data.get("name", "")
        filings_data = data.get("filings", {}).get("recent", {})

        # EDGAR returns parallel arrays — zip them into records
        accessions   = filings_data.get("accessionNumber", [])
        form_types   = filings_data.get("form", [])
        filing_dates = filings_data.get("filingDate", [])
        primary_docs = filings_data.get("primaryDocument", [])
        file_sizes   = filings_data.get("size", [])

        new_filings = []
        for acc, form, date, doc, size in zip(
            accessions, form_types, filing_dates, primary_docs, file_sizes
        ):
            if form not in FORM_TYPES:
                continue
            if acc in self._seen[cik]:
                continue

            self._seen[cik].add(acc)

            # Trim to 1-year lookback on first run to avoid flooding
            if not self._is_recent(date):
                continue

            doc_url = f"{EDGAR_BASE_URL}/{int(cik)}/{acc.replace('-', '')}/{doc}"
            event_id = acc.replace("-", "")  # Normalised accession as key

            new_filings.append({
                "event_id":         event_id,
                "cik":              cik,
                "company_name":     company_name,
                "ticker":           ticker,
                "form_type":        form,
                "filing_date":      date,
                "accession_number": acc,
                "document_url":     doc_url,
                "filing_size_bytes": int(size) if size else None,
                "ingested_at":      int(time.time() * 1000),
            })

        return new_filings

    @staticmethod
    def _is_recent(date_str: str, lookback_days: int = 365) -> bool:
        """Only produce filings from the last N days (avoids flood on first run)."""
        try:
            filing_date = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
            return filing_date >= cutoff
        except ValueError:
            return False

    # ------------------------------------------------------------------
    # Long-lived service entry point
    # ------------------------------------------------------------------

    def run_loop(self) -> None:
        logger.info("SecFilingProducer starting poll loop",
                    extra={"interval_s": self.POLL_INTERVAL_SECONDS,
                           "watchlist_size": len(CIK_TO_TICKER)})
        while True:
            loop_start = time.monotonic()
            try:
                self.fetch_and_produce()
            except Exception as exc:  # pylint: disable=broad-except
                logger.exception("Unhandled error in SecFilingProducer loop: %s", exc)

            elapsed = time.monotonic() - loop_start
            time.sleep(max(0.0, self.POLL_INTERVAL_SECONDS - elapsed))
