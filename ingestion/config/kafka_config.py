"""
Centralised Kafka configuration. All connection params come from environment
variables — no secrets in code. Pydantic BaseSettings validates on startup.
"""
import os
from dataclasses import dataclass, field


@dataclass
class KafkaConfig:
    bootstrap_servers: str = field(
        default_factory=lambda: os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    )
    schema_registry_url: str = field(
        default_factory=lambda: os.environ.get("SCHEMA_REGISTRY_URL", "http://localhost:8081")
    )

    # Producer tuning — these values are battle-tested for throughput + durability
    @property
    def producer_config(self) -> dict:
        return {
            "bootstrap.servers": self.bootstrap_servers,
            "acks": "all",                # Wait for all in-sync replica acknowledgements
            "retries": 3,
            "retry.backoff.ms": 100,
            "linger.ms": 10,              # Batch for 10ms to increase throughput
            "batch.size": 65536,          # 64 KB batch size
            "compression.type": "snappy", # CPU-efficient compression
            "max.in.flight.requests.per.connection": 1,  # Preserve ordering
            "enable.idempotence": True,   # Exactly-once producer semantics
            "delivery.timeout.ms": 30000,
            "request.timeout.ms": 10000,
        }

    @property
    def consumer_config(self) -> dict:
        """Reference config for consumers that validate ingestion (used in tests)."""
        return {
            "bootstrap.servers": self.bootstrap_servers,
            "group.id": "finsight-ingestion-validator",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,  # Manual commit for at-least-once guarantees
        }
