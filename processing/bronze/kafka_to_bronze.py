"""
bronze/kafka_to_bronze.py

Bronze Layer — Raw Landing Zone.

Philosophy: "Store everything, transform nothing."
  - Read raw bytes from Kafka (Avro)
  - Add ingestion metadata (batch_id, bronze_ingested_at, kafka offsets)
  - Write to Delta Lake with APPEND — never modify
  - Preserve the original Avro payload as a binary column for auditability

This job runs as a continuous Structured Streaming query.
One instance per Kafka topic (4 topics = 4 streaming queries in separate processes).

Why Bronze is append-only:
  - Auditability: you can always replay from raw if Silver transforms have bugs
  - Schema drift: raw bytes survive schema changes that would break typed writes
  - Debugging: "what did we actually receive?" is answerable without Kafka retention

Interview talking point:
  "Bronze is our immutable audit log. If a Silver transform had a bug six months ago,
   we can reprocess from Bronze without touching Kafka. That's the key reason for the
   medallion separation — not just organisation."
"""
import logging
import os
import sys
import uuid
from datetime import datetime, timezone

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, BinaryType,
    LongType, IntegerType, TimestampType
)
from delta.tables import DeltaTable

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.spark_session import get_spark, BRONZE_BASE, CHECKPOINT, KAFKA_BOOTSTRAP

logger = logging.getLogger("finsight.bronze")

# ── Topic → Bronze path mapping ─────────────────────────────────────────────
TOPIC_CONFIG: dict[str, dict] = {
    "raw.news": {
        "path":       f"{BRONZE_BASE}/news",
        "checkpoint": f"{CHECKPOINT}/bronze/news",
        "partitions": ["year", "month", "day"],
    },
    "raw.market_ticks": {
        "path":       f"{BRONZE_BASE}/market_ticks",
        "checkpoint": f"{CHECKPOINT}/bronze/market_ticks",
        "partitions": ["year", "month", "day", "symbol"],
    },
    "raw.sec_filings": {
        "path":       f"{BRONZE_BASE}/sec_filings",
        "checkpoint": f"{CHECKPOINT}/bronze/sec_filings",
        "partitions": ["year", "month"],
    },
    "raw.earnings_transcripts": {
        "path":       f"{BRONZE_BASE}/earnings_transcripts",
        "checkpoint": f"{CHECKPOINT}/bronze/earnings_transcripts",
        "partitions": ["fiscal_year", "quarter"],
    },
}

# Bronze schema — wraps the raw Kafka message with metadata
BRONZE_SCHEMA = StructType([
    # Kafka envelope
    StructField("kafka_topic",      StringType(),    nullable=False),
    StructField("kafka_partition",  IntegerType(),   nullable=False),
    StructField("kafka_offset",     LongType(),      nullable=False),
    StructField("kafka_timestamp",  TimestampType(), nullable=True),
    StructField("kafka_key",        StringType(),    nullable=True),
    # Raw payload (binary Avro — preserved exactly as received)
    StructField("raw_payload",      BinaryType(),    nullable=False),
    # Bronze metadata
    StructField("batch_id",         StringType(),    nullable=False),
    StructField("bronze_ingested_at", TimestampType(), nullable=False),
    # Partitioning helpers (derived from kafka_timestamp)
    StructField("year",   StringType(), nullable=False),
    StructField("month",  StringType(), nullable=False),
    StructField("day",    StringType(), nullable=False),
])


def initialize_bronze_table(spark: SparkSession, topic: str) -> None:
    """
    Create the Bronze Delta table if it doesn't exist.
    Sets table properties for optimised read performance.
    """
    config = TOPIC_CONFIG[topic]
    path = config["path"]
    partitions = config["partitions"]

    if not DeltaTable.isDeltaTable(spark, path):
        logger.info("Initialising Bronze Delta table at %s", path)

        # Create empty Delta table with the bronze schema
        (
            spark.createDataFrame([], BRONZE_SCHEMA)
            .write
            .format("delta")
            .mode("overwrite")
            .partitionBy(*partitions)
            .option("delta.autoOptimize.optimizeWrite", "true")
            .option("delta.autoOptimize.autoCompact", "true")
            .option("delta.logRetentionDuration", "interval 90 days")
            .option("delta.deletedFileRetentionDuration", "interval 7 days")
            .save(path)
        )

        # Set table-level properties via SQL (cleaner than options in write)
        spark.sql(f"""
            ALTER TABLE delta.`{path}`
            SET TBLPROPERTIES (
                'delta.enableChangeDataFeed' = 'true',
                'delta.minReaderVersion' = '2',
                'delta.minWriterVersion' = '5',
                'finsight.layer' = 'bronze',
                'finsight.source_topic' = '{topic}'
            )
        """)
        logger.info("Bronze table created: %s", path)
    else:
        logger.info("Bronze table already exists: %s", path)


def build_bronze_stream(spark: SparkSession, topic: str) -> DataFrame:
    """
    Read from Kafka and add Bronze envelope metadata.
    The raw Avro payload is stored as-is in raw_payload — no deserialization here.
    """
    batch_id = str(uuid.uuid4())

    raw_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe",               topic)
        .option("startingOffsets",         "earliest")
        .option("maxOffsetsPerTrigger",    50_000)      # Backpressure
        .option("failOnDataLoss",          "false")     # Prod: true after burn-in
        .option("kafka.group.id",          f"finsight-bronze-{topic.replace('.', '-')}")
        .option("kafka.session.timeout.ms","30000")
        .load()
    )

    bronze_df = (
        raw_df
        .withColumn("kafka_topic",     F.lit(topic))
        .withColumn("kafka_partition", F.col("partition").cast(IntegerType()))
        .withColumn("kafka_offset",    F.col("offset").cast(LongType()))
        .withColumn("kafka_timestamp", F.col("timestamp").cast(TimestampType()))
        .withColumn("kafka_key",       F.col("key").cast(StringType()))
        .withColumn("raw_payload",     F.col("value").cast(BinaryType()))
        .withColumn("batch_id",        F.lit(batch_id))
        .withColumn("bronze_ingested_at",
                    F.current_timestamp())
        # Partition columns from kafka_timestamp
        .withColumn("year",  F.date_format("kafka_timestamp", "yyyy"))
        .withColumn("month", F.date_format("kafka_timestamp", "MM"))
        .withColumn("day",   F.date_format("kafka_timestamp", "dd"))
        .select(
            "kafka_topic", "kafka_partition", "kafka_offset",
            "kafka_timestamp", "kafka_key", "raw_payload",
            "batch_id", "bronze_ingested_at", "year", "month", "day",
        )
    )
    return bronze_df


def write_bronze_stream(
    df: DataFrame,
    topic: str,
    trigger_interval: str = "30 seconds",
) -> None:
    """
    Write the Bronze stream to Delta Lake using foreachBatch.

    Why foreachBatch instead of direct Delta write?
      - Allows us to add OPTIMIZE + ZORDER after each micro-batch
      - Enables per-batch metrics and alerting
      - More control over exactly-once semantics with idempotent writes
    """
    config = TOPIC_CONFIG[topic]
    path = config["path"]
    partitions = config["partitions"]

    def process_batch(batch_df: DataFrame, batch_id: int) -> None:
        if batch_df.isEmpty():
            logger.debug("Empty micro-batch %d — skipping", batch_id)
            return

        record_count = batch_df.count()
        logger.info("Bronze micro-batch %d: %d records", batch_id, record_count)

        # Append to Delta — Bronze is always append-only
        (
            batch_df
            .write
            .format("delta")
            .mode("append")
            .partitionBy(*partitions)
            .option("mergeSchema", "false")  # Strict: fail on schema drift
            .save(path)
        )

        # Run OPTIMIZE every 10 batches to prevent small file problem
        if batch_id % 10 == 0:
            logger.info("Running OPTIMIZE on Bronze table: %s", path)
            spark = batch_df.sparkSession
            spark.sql(f"OPTIMIZE delta.`{path}`")

    query = (
        df.writeStream
        .foreachBatch(process_batch)
        .option("checkpointLocation", config["checkpoint"])
        .trigger(processingTime=trigger_interval)
        .queryName(f"bronze_{topic.replace('.', '_')}")
        .start()
    )

    logger.info(
        "Bronze stream started",
        extra={"topic": topic, "path": path, "trigger": trigger_interval}
    )
    return query


def run(topic: str) -> None:
    """
    Entrypoint for a single-topic Bronze ingestion job.
    Run one process per topic for independent scaling and failure isolation.
    """
    if topic not in TOPIC_CONFIG:
        raise ValueError(f"Unknown topic: {topic}. Valid: {list(TOPIC_CONFIG)}")

    spark = get_spark(
        app_name=f"Bronze.{topic}",
        shuffle_partitions=4,
        enable_streaming=True,
    )

    initialize_bronze_table(spark, topic)
    stream_df = build_bronze_stream(spark, topic)
    query = write_bronze_stream(stream_df, topic)

    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        logger.info("Stopping Bronze stream for topic: %s", topic)
        query.stop()
    finally:
        spark.stop()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True, choices=list(TOPIC_CONFIG))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    run(args.topic)
