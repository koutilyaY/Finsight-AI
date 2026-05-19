"""
feast/data_sources.py

Data source definitions — where Feast reads features from.

Offline sources  → Delta Lake Gold tables (via Spark)
Stream sources   → Kafka topics (for real-time feature push)

The offline source is used for:
  1. Historical training data retrieval (point-in-time join)
  2. Materialisation into the online store (Redis)

Naming convention: <layer>_<domain>_source
"""
import os
from feast import SparkSource, KafkaSource
from feast.data_format import AvroFormat
from feast.types import String, Float32, Float64, Int64, Bool, UnixTimestamp

GOLD_BASE = os.environ.get("GOLD_PATH", "s3a://finsight-gold")
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
SCHEMA_REGISTRY = os.environ.get("SCHEMA_REGISTRY_URL", "http://schema-registry:8081")

# ── Symbol Sentiment (Gold Delta table) ─────────────────────────────────────
symbol_sentiment_source = SparkSource(
    name="gold_symbol_sentiment_source",
    path=f"{GOLD_BASE}/symbol_sentiment",
    file_format="delta",
    timestamp_field="event_date",
    created_timestamp_column="gold_processed_at",
    description="Per-symbol daily sentiment + price aggregates from Gold Delta table.",
    tags={"layer": "gold", "domain": "sentiment_market"},
)

# ── Anomaly Signals (Gold Delta table) ─────────────────────────────────────
anomaly_signals_source = SparkSource(
    name="gold_anomaly_signals_source",
    path=f"{GOLD_BASE}/anomaly_signals",
    file_format="delta",
    timestamp_field="candle_ts",
    created_timestamp_column="gold_processed_at",
    description="Per-symbol per-minute anomaly signals from Gold Delta table.",
    tags={"layer": "gold", "domain": "anomaly"},
)

# ── Real-time market tick stream (Kafka → push-based online feature) ─────────
# Used for low-latency inference: push latest tick features directly to Redis
# without waiting for the next materialisation batch.
market_tick_stream_source = KafkaSource(
    name="market_tick_stream_source",
    kafka_bootstrap_servers=KAFKA_BOOTSTRAP,
    topic="raw.market_ticks",
    timestamp_field="ingested_at",
    batch_source=anomaly_signals_source,   # Fallback for historical queries
    message_format=AvroFormat(
        schema_registry_address=SCHEMA_REGISTRY,
        record_name="MarketTick",
        record_namespace="com.finsight.ingestion.v1",
    ),
    description=(
        "Real-time market tick stream. Features pushed directly to Redis "
        "on each message — latency < 500ms from exchange to Redis."
    ),
    tags={"layer": "streaming", "domain": "market"},
)
