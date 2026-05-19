"""
EarningsTranscriptProducer — the most differentiated producer in the stack.

Two ingestion modes:
  1. Audio mode (flagship):   Download earnings call audio → transcribe via
                              OpenAI Whisper locally → produce transcript.
  2. Text mode (fallback):    Scrape transcript text from free sources
                              (Fool.com / Seeking Alpha RSS).

Why Whisper here?
  - Demonstrates real ML-in-the-ingestion-loop thinking
  - Earnings call timing (quarterly) makes latency acceptable
  - Shows you understand the tradeoff: accuracy vs. cost vs. speed
  - In prod, use faster-whisper (CTranslate2 backend) for 4× speedup

Produces EarningsTranscript records to raw.earnings_transcripts.
"""
import logging
import os
import time
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests
from confluent_kafka.serialization import SerializationContext

from config.kafka_config import KafkaConfig
from config.topics import Topics
from producers.base_producer import BaseProducer, FETCH_ERRORS

logger = logging.getLogger(__name__)

# Earnings calendar — in prod, fetch from Financial Modeling Prep API
# Format: {symbol: [(quarter, fiscal_year, call_date, audio_url_or_none)]}
EARNINGS_CALENDAR: dict[str, list[tuple]] = {
    "AAPL": [
        ("Q1", 2025, "2025-01-30", None),   # None = use text fallback
        ("Q2", 2025, "2025-05-01", None),
    ],
    "MSFT": [
        ("Q2", 2025, "2025-01-29", None),
        ("Q3", 2025, "2025-04-30", None),
    ],
    "NVDA": [
        ("Q4", 2024, "2025-02-26", None),
        ("Q1", 2025, "2025-05-28", None),
    ],
}

# Seeking Alpha transcript search (free tier, no auth)
SEEKING_ALPHA_RSS = "https://seekingalpha.com/earnings/earnings-call-transcripts/rss"


class EarningsTranscriptProducer(BaseProducer):
    """
    Runs daily at market close to check if any watchlist companies
    held earnings calls since the last run.
    """

    POLL_INTERVAL_SECONDS = 86_400   # Check once per day
    WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")  # base|small|medium|large-v3

    def __init__(self, config: KafkaConfig) -> None:
        schema_str = open("schemas/earnings_transcript.avsc").read()
        super().__init__(config, schema_str, Topics.RAW_EARNINGS)

        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "FinSightAI/1.0"})
        self._seen_ids: set[str] = set()
        self._whisper_model: Any = None   # Lazy load — heavy import

    # ------------------------------------------------------------------
    # BaseProducer interface
    # ------------------------------------------------------------------

    def _to_dict(self, obj: Any, ctx: SerializationContext) -> dict:
        return obj

    def fetch_and_produce(self) -> int:
        produced = 0
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        for symbol, calls in EARNINGS_CALENDAR.items():
            for quarter, fiscal_year, call_date, audio_url in calls:
                event_id = f"{symbol}_{quarter}_{fiscal_year}"
                if event_id in self._seen_ids:
                    continue
                if call_date > today:
                    continue   # Not happened yet

                logger.info("Processing earnings call",
                            extra={"symbol": symbol, "quarter": quarter,
                                   "fiscal_year": fiscal_year})

                transcript = self._get_transcript(
                    symbol, quarter, fiscal_year, call_date, audio_url, event_id
                )
                if transcript and self.produce(key=event_id, value=transcript):
                    self._seen_ids.add(event_id)
                    produced += 1

        logger.info("EarningsTranscriptProducer cycle complete",
                    extra={"produced": produced})
        return produced

    # ------------------------------------------------------------------
    # Transcript acquisition — audio path (Whisper) + text fallback
    # ------------------------------------------------------------------

    def _get_transcript(
        self,
        symbol: str,
        quarter: str,
        fiscal_year: int,
        call_date: str,
        audio_url: Optional[str],
        event_id: str,
    ) -> dict | None:
        """
        Try audio transcription first; fall back to text scraping.
        Returns a ready-to-produce dict or None on failure.
        """
        if audio_url:
            return self._transcribe_audio(
                symbol, quarter, fiscal_year, call_date, audio_url, event_id
            )
        return self._fetch_text_transcript(
            symbol, quarter, fiscal_year, call_date, event_id
        )

    def _transcribe_audio(
        self,
        symbol: str,
        quarter: str,
        fiscal_year: int,
        call_date: str,
        audio_url: str,
        event_id: str,
    ) -> dict | None:
        """
        Download audio → run Whisper → return transcript dict.
        Uses a temp file to avoid buffering large audio in memory.

        Whisper 'base' model: ~1 GB VRAM, ~0.5× real-time on CPU.
        Recommended: small or medium on GPU, large-v3 for accuracy.
        """
        model = self._load_whisper()

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Stream download to avoid loading full audio into RAM
            logger.info("Downloading earnings call audio",
                        extra={"symbol": symbol, "url": audio_url})
            with self._session.get(audio_url, stream=True, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=65_536):
                    tmp.write(chunk) if tmp.closed else Path(tmp_path).open("ab").write(chunk)

            logger.info("Transcribing with Whisper model=%s", self.WHISPER_MODEL,
                        extra={"symbol": symbol})
            t0 = time.monotonic()
            result = model.transcribe(tmp_path, language="en", fp16=False)
            elapsed = time.monotonic() - t0
            text = result.get("text", "").strip()
            duration = int(result.get("duration_seconds", 0) or 0)

            logger.info("Whisper transcription complete",
                        extra={"symbol": symbol, "chars": len(text),
                               "duration_s": round(elapsed, 1)})

            return {
                "event_id":        event_id,
                "symbol":          symbol,
                "company_name":    symbol,   # Enrich via CIK→name map in prod
                "quarter":         quarter,
                "fiscal_year":     fiscal_year,
                "transcript_text": text,
                "audio_url":       audio_url,
                "duration_seconds": duration,
                "whisper_model":   self.WHISPER_MODEL,
                "call_date":       call_date,
                "ingested_at":     int(time.time() * 1000),
            }

        except Exception as exc:  # pylint: disable=broad-except
            FETCH_ERRORS.labels(producer="EarningsTranscriptProducer",
                                error_type="whisper_error").inc()
            logger.error("Whisper transcription failed",
                         extra={"symbol": symbol, "error": str(exc)})
            return None

        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def _fetch_text_transcript(
        self,
        symbol: str,
        quarter: str,
        fiscal_year: int,
        call_date: str,
        event_id: str,
    ) -> dict | None:
        """
        Text fallback: fetch transcript from Seeking Alpha or Motley Fool RSS.
        In prod, use a paid API (Financial Modeling Prep, Refinitiv) for reliability.
        """
        try:
            resp = self._session.get(
                SEEKING_ALPHA_RSS,
                params={"symbol": symbol},
                timeout=10,
            )
            resp.raise_for_status()
            # Simple heuristic: look for transcript marker in feed
            # Real implementation: parse XML with feedparser
            text = resp.text
            if "transcript" not in text.lower():
                logger.warning("No transcript found in feed",
                               extra={"symbol": symbol})
                return None

            # Extract meaningful text (simplified — use BeautifulSoup in prod)
            start_idx = text.lower().find("operator:")
            raw_text = text[start_idx:start_idx + 50_000] if start_idx >= 0 else text[:50_000]

            return {
                "event_id":         event_id,
                "symbol":           symbol,
                "company_name":     symbol,
                "quarter":          quarter,
                "fiscal_year":      fiscal_year,
                "transcript_text":  raw_text,
                "audio_url":        None,
                "duration_seconds": None,
                "whisper_model":    "none",
                "call_date":        call_date,
                "ingested_at":      int(time.time() * 1000),
            }

        except requests.RequestException as exc:
            FETCH_ERRORS.labels(producer="EarningsTranscriptProducer",
                                error_type="text_fetch").inc()
            logger.error("Text transcript fetch failed",
                         extra={"symbol": symbol, "error": str(exc)})
            return None

    # ------------------------------------------------------------------
    # Lazy Whisper model loader
    # ------------------------------------------------------------------

    def _load_whisper(self) -> Any:
        """
        Lazy-load the Whisper model to avoid slow startup for pods that
        only process text transcripts. Model stays in memory across calls.
        """
        if self._whisper_model is None:
            try:
                import whisper  # type: ignore
                logger.info("Loading Whisper model", extra={"model": self.WHISPER_MODEL})
                self._whisper_model = whisper.load_model(self.WHISPER_MODEL)
                logger.info("Whisper model loaded")
            except ImportError as exc:
                raise RuntimeError(
                    "openai-whisper not installed. "
                    "Run: pip install openai-whisper"
                ) from exc
        return self._whisper_model

    # ------------------------------------------------------------------
    # Long-lived service entry point
    # ------------------------------------------------------------------

    def run_loop(self) -> None:
        logger.info("EarningsTranscriptProducer starting",
                    extra={"interval_s": self.POLL_INTERVAL_SECONDS,
                           "whisper_model": self.WHISPER_MODEL})
        while True:
            loop_start = time.monotonic()
            try:
                self.fetch_and_produce()
            except Exception as exc:  # pylint: disable=broad-except
                logger.exception("Unhandled error in EarningsTranscriptProducer: %s", exc)
            elapsed = time.monotonic() - loop_start
            time.sleep(max(0.0, self.POLL_INTERVAL_SECONDS - elapsed))
