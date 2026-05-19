"""
Single source of truth for all Kafka topic names and their configuration.
Import Topics.* everywhere — never hardcode topic strings in producers.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class TopicConfig:
    name: str
    partitions: int
    replication_factor: int
    retention_ms: int       # -1 = infinite
    cleanup_policy: str     # delete | compact | delete,compact
    max_message_bytes: int  # bytes


class Topics:
    # Raw ingestion topics (Bronze layer landing zone)
    RAW_NEWS              = "raw.news"
    RAW_MARKET_TICKS      = "raw.market_ticks"
    RAW_SEC_FILINGS       = "raw.sec_filings"
    RAW_EARNINGS          = "raw.earnings_transcripts"

    # Dead letter queues — one per raw topic
    DLQ_NEWS              = "raw.news.dlq"
    DLQ_MARKET_TICKS      = "raw.market_ticks.dlq"
    DLQ_SEC_FILINGS       = "raw.sec_filings.dlq"
    DLQ_EARNINGS          = "raw.earnings_transcripts.dlq"

    # Internal Kafka Connect topics (auto-managed)
    CONNECT_CONFIGS       = "_connect-configs"
    CONNECT_OFFSETS       = "_connect-offsets"
    CONNECT_STATUS        = "_connect-status"


TOPIC_CONFIGS: dict[str, TopicConfig] = {
    # High-volume: 12 partitions, 7-day retention, snappy compression
    Topics.RAW_NEWS: TopicConfig(
        name=Topics.RAW_NEWS,
        partitions=12,
        replication_factor=3,           # 1 for local dev, 3 for prod
        retention_ms=7 * 24 * 60 * 60 * 1000,
        cleanup_policy="delete",
        max_message_bytes=1_048_576     # 1 MB — news articles are small
    ),
    # Highest volume: 24 partitions (one per symbol group), 3-day retention
    Topics.RAW_MARKET_TICKS: TopicConfig(
        name=Topics.RAW_MARKET_TICKS,
        partitions=24,
        replication_factor=3,
        retention_ms=3 * 24 * 60 * 60 * 1000,
        cleanup_policy="delete",
        max_message_bytes=65_536        # Ticks are tiny
    ),
    # Lower volume: 4 partitions, 30-day retention (filings are infrequent but large)
    Topics.RAW_SEC_FILINGS: TopicConfig(
        name=Topics.RAW_SEC_FILINGS,
        partitions=4,
        replication_factor=3,
        retention_ms=30 * 24 * 60 * 60 * 1000,
        cleanup_policy="delete",
        max_message_bytes=10_485_760    # 10 MB — filings can be large
    ),
    # Low volume, large messages: transcripts can be 100K+ chars
    Topics.RAW_EARNINGS: TopicConfig(
        name=Topics.RAW_EARNINGS,
        partitions=4,
        replication_factor=3,
        retention_ms=90 * 24 * 60 * 60 * 1000,
        cleanup_policy="delete",
        max_message_bytes=10_485_760
    ),
    # DLQ topics — same partitions as source, compact for visibility
    Topics.DLQ_NEWS: TopicConfig(
        name=Topics.DLQ_NEWS,
        partitions=12, replication_factor=3,
        retention_ms=30 * 24 * 60 * 60 * 1000,
        cleanup_policy="delete,compact",
        max_message_bytes=10_485_760
    ),
    Topics.DLQ_MARKET_TICKS: TopicConfig(
        name=Topics.DLQ_MARKET_TICKS,
        partitions=24, replication_factor=3,
        retention_ms=30 * 24 * 60 * 60 * 1000,
        cleanup_policy="delete,compact",
        max_message_bytes=1_048_576
    ),
    Topics.DLQ_SEC_FILINGS: TopicConfig(
        name=Topics.DLQ_SEC_FILINGS,
        partitions=4, replication_factor=3,
        retention_ms=30 * 24 * 60 * 60 * 1000,
        cleanup_policy="delete,compact",
        max_message_bytes=10_485_760
    ),
    Topics.DLQ_EARNINGS: TopicConfig(
        name=Topics.DLQ_EARNINGS,
        partitions=4, replication_factor=3,
        retention_ms=30 * 24 * 60 * 60 * 1000,
        cleanup_policy="delete,compact",
        max_message_bytes=10_485_760
    ),
}
