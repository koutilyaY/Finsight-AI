"""
BaseProducer — reusable foundation for all FinSight ingestion producers.

What it handles so concrete producers don't have to:
  - Avro serialization via Schema Registry
  - Exponential backoff retry (3 attempts)
  - Dead letter queue routing on permanent failure
  - Prometheus counter / histogram instrumentation
  - Structured logging with correlation IDs
  - Graceful flush on shutdown
"""
import logging
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Optional

from confluent_kafka import Producer, KafkaException
from confluent_kafka.schema_registry import SchemaRegistryClient
from confluent_kafka.schema_registry.avro import AvroSerializer
from confluent_kafka.serialization import SerializationContext, MessageField
from prometheus_client import Counter, Histogram, Gauge

from config.kafka_config import KafkaConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prometheus metrics — registered once at module load, shared across instances
# ---------------------------------------------------------------------------
MESSAGES_PRODUCED = Counter(
    "finsight_messages_produced_total",
    "Total messages produced to Kafka",
    ["topic", "status"],   # status: success | dlq
)
PRODUCE_LATENCY = Histogram(
    "finsight_produce_latency_seconds",
    "End-to-end time to produce one message (including serialization)",
    ["topic"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
DLQ_MESSAGES = Counter(
    "finsight_dlq_messages_total",
    "Messages routed to the dead letter queue after exhausting retries",
    ["source_topic"],
)
FETCH_ERRORS = Counter(
    "finsight_fetch_errors_total",
    "Errors fetching data from external sources",
    ["producer", "error_type"],
)
PRODUCER_QUEUE_SIZE = Gauge(
    "finsight_producer_queue_messages",
    "Number of messages currently in the producer send queue",
    ["topic"],
)


class BaseProducer(ABC):
    """
    Abstract base class. Subclasses implement:
      - _to_dict(obj, ctx) → dict      (Avro serialization mapping)
      - fetch_and_produce()  → int     (pull from source, call self.produce())
    """

    MAX_RETRIES = 3
    BASE_BACKOFF_MS = 100  # Doubles each retry: 100ms, 200ms, 400ms

    def __init__(self, config: KafkaConfig, schema_str: str, topic: str) -> None:
        self.config = config
        self.topic = topic

        # Schema Registry client + Avro serializer
        self._schema_registry = SchemaRegistryClient({"url": config.schema_registry_url})
        self._avro_serializer = AvroSerializer(
            self._schema_registry,
            schema_str,
            self._to_dict,
        )

        self._producer = Producer(config.producer_config)
        logger.info(
            "Producer initialised",
            extra={"topic": topic, "producer": self.__class__.__name__},
        )

    # ------------------------------------------------------------------
    # Abstract interface — implement in every concrete producer
    # ------------------------------------------------------------------

    @abstractmethod
    def _to_dict(self, obj: Any, ctx: SerializationContext) -> dict:
        """Convert a domain object to a plain dict for Avro serialization."""

    @abstractmethod
    def fetch_and_produce(self) -> int:
        """
        Fetch a batch from the data source and call self.produce() for each record.
        Returns the number of messages successfully queued.
        """

    # ------------------------------------------------------------------
    # Core produce path
    # ------------------------------------------------------------------

    def produce(
        self,
        key: str,
        value: Any,
        headers: Optional[dict[str, str]] = None,
        correlation_id: Optional[str] = None,
    ) -> bool:
        """
        Serialise and produce one message with retry + DLQ fallback.

        Returns True  → queued successfully (delivery confirmed via callback).
                False → sent to DLQ after MAX_RETRIES exhausted.
        """
        correlation_id = correlation_id or str(uuid.uuid4())
        headers = {**(headers or {}), "correlation_id": correlation_id,
                   "producer": self.__class__.__name__}

        start = time.monotonic()

        for attempt in range(self.MAX_RETRIES):
            try:
                serialized = self._avro_serializer(
                    value,
                    SerializationContext(self.topic, MessageField.VALUE),
                )
                self._producer.produce(
                    topic=self.topic,
                    key=key.encode("utf-8"),
                    value=serialized,
                    headers=headers,
                    on_delivery=self._delivery_callback,
                )
                # Non-blocking poll to trigger delivery callbacks
                self._producer.poll(0)

                latency = time.monotonic() - start
                PRODUCE_LATENCY.labels(topic=self.topic).observe(latency)
                MESSAGES_PRODUCED.labels(topic=self.topic, status="success").inc()
                PRODUCER_QUEUE_SIZE.labels(topic=self.topic).set(len(self._producer))
                return True

            except BufferError:
                # Producer queue full — flush before retrying
                logger.warning(
                    "Producer queue full, flushing",
                    extra={"topic": self.topic, "attempt": attempt + 1,
                           "correlation_id": correlation_id},
                )
                self._producer.flush(timeout=5.0)

            except KafkaException as exc:
                backoff_s = (self.BASE_BACKOFF_MS * (2 ** attempt)) / 1000
                logger.error(
                    "Kafka produce error",
                    extra={"topic": self.topic, "attempt": attempt + 1,
                           "error": str(exc), "correlation_id": correlation_id,
                           "backoff_s": backoff_s},
                )
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(backoff_s)

        # All retries exhausted
        logger.error(
            "Routing to DLQ after %d failed attempts",
            self.MAX_RETRIES,
            extra={"topic": self.topic, "key": key, "correlation_id": correlation_id},
        )
        self._send_to_dlq(key, value, correlation_id)
        MESSAGES_PRODUCED.labels(topic=self.topic, status="dlq").inc()
        return False

    # ------------------------------------------------------------------
    # Dead letter queue
    # ------------------------------------------------------------------

    def _send_to_dlq(self, key: str, value: Any, correlation_id: str) -> None:
        """
        Publish a failed message to <topic>.dlq with diagnostic headers.
        DLQ payload is raw bytes (no Avro) so it's always inspectable.
        """
        dlq_topic = f"{self.topic}.dlq"
        try:
            self._producer.produce(
                topic=dlq_topic,
                key=key.encode("utf-8"),
                value=str(value).encode("utf-8"),
                headers={
                    "original_topic": self.topic,
                    "correlation_id": correlation_id,
                    "failed_at_ms": str(int(time.time() * 1000)),
                    "producer": self.__class__.__name__,
                },
            )
            self._producer.poll(0)
            DLQ_MESSAGES.labels(source_topic=self.topic).inc()
        except Exception as exc:  # pylint: disable=broad-except
            # DLQ failure is critical — alert here in prod (PagerDuty / SNS)
            logger.critical(
                "DLQ send FAILED — message lost",
                extra={"dlq_topic": dlq_topic, "correlation_id": correlation_id,
                       "error": str(exc)},
            )

    # ------------------------------------------------------------------
    # Delivery callback + housekeeping
    # ------------------------------------------------------------------

    def _delivery_callback(self, err: Optional[Exception], msg: Any) -> None:
        if err:
            logger.error(
                "Delivery failed",
                extra={"topic": msg.topic(), "partition": msg.partition(),
                       "error": str(err)},
            )
        else:
            logger.debug(
                "Message delivered",
                extra={"topic": msg.topic(), "partition": msg.partition(),
                       "offset": msg.offset()},
            )

    def flush(self, timeout: float = 30.0) -> None:
        """Block until all queued messages are delivered or timeout is reached."""
        remaining = self._producer.flush(timeout=timeout)
        if remaining > 0:
            logger.warning(
                "%d messages not flushed within %.1f seconds",
                remaining, timeout,
                extra={"topic": self.topic},
            )

    def __del__(self) -> None:
        try:
            self.flush()
        except Exception:  # pylint: disable=broad-except
            pass
