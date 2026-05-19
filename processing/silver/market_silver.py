"""
silver/market_silver.py

Silver Layer — Market Ticks.

Reads raw MarketTick events from Bronze Delta and produces:
  1. Cleaned individual ticks (null guards, type validation)
  2. OHLCV 1-minute candles via window aggregation
  3. Z-score based anomaly flag (price move > 3σ from rolling 20-period mean)
  4. Bid-ask spread and mid-price computation
  5. Rolling VWAP (volume-weighted average price)

Why OHLCV in Silver (not Gold)?
  Silver = "trusted, typed data". OHLCV is a standard financial primitive,
  not a business aggregate. Every downstream consumer (ML models, dashboards,
  alert engines) needs candles — computing them once in Silver is more efficient
  than every consumer doing it independently.

Interview talking point:
  "I compute OHLCV in Silver rather than Gold because it's a lossless compression
   of tick data, not a business metric. Gold is for joins across data types —
   e.g. joining Silver candles with Silver sentiment to produce a fear/greed signal.
   Keeping Gold transforms in dbt means business logic is version-controlled and
   testable independently of the Spark job."
"""
import logging
import os
import sys
from datetime import datetime, timezone, timedelta

from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    LongType, TimestampType, BooleanType
)
from delta.tables import DeltaTable

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.spark_session import get_spark, BRONZE_BASE, SILVER_BASE

logger = logging.getLogger("finsight.silver.market")

BRONZE_PATH = f"{BRONZE_BASE}/market_ticks"
SILVER_TICKS_PATH  = f"{SILVER_BASE}/market_ticks"
SILVER_CANDLES_PATH = f"{SILVER_BASE}/market_candles_1min"

# Market tick Avro schema (mirrors market_tick.avsc)
MARKET_TICK_AVRO = """
{
  "type": "record",
  "name": "MarketTick",
  "namespace": "com.finsight.ingestion.v1",
  "fields": [
    {"name": "event_id",    "type": "string"},
    {"name": "symbol",      "type": "string"},
    {"name": "price",       "type": "double"},
    {"name": "volume",      "type": "long"},
    {"name": "bid",         "type": "double"},
    {"name": "ask",         "type": "double"},
    {"name": "change_pct",  "type": "double"},
    {"name": "market_cap",  "type": ["null", "double"], "default": null},
    {"name": "timestamp",   "type": {"type": "long", "logicalType": "timestamp-millis"}},
    {"name": "exchange",    "type": "string"},
    {"name": "ingested_at", "type": {"type": "long", "logicalType": "timestamp-millis"}}
  ]
}
"""


def deserialize_ticks(bronze_df: DataFrame) -> DataFrame:
    """Deserialise Avro + basic type casting."""
    from pyspark.sql.avro.functions import from_avro

    return (
        bronze_df
        .withColumn("parsed", from_avro(F.col("raw_payload"), MARKET_TICK_AVRO))
        .select(
            "bronze_ingested_at",
            F.col("parsed.event_id").alias("event_id"),
            F.col("parsed.symbol").alias("symbol"),
            F.col("parsed.price").alias("price"),
            F.col("parsed.volume").alias("volume"),
            F.col("parsed.bid").alias("bid"),
            F.col("parsed.ask").alias("ask"),
            F.col("parsed.change_pct").alias("change_pct"),
            F.col("parsed.market_cap").alias("market_cap"),
            (F.col("parsed.timestamp") / 1000).cast(TimestampType()).alias("tick_timestamp"),
            F.col("parsed.exchange").alias("exchange"),
        )
    )


def clean_ticks(df: DataFrame) -> DataFrame:
    """
    Guard against bad data from Alpha Vantage:
      - price must be > 0
      - bid must be <= ask (bid-ask inversion = data error)
      - volume must be >= 0
      - spread must be < 5% of price (fat-finger guard)
    """
    cleaned = (
        df
        .filter(F.col("price") > 0)
        .filter(F.col("volume") >= 0)
        .filter(F.col("bid") <= F.col("ask"))
        .filter(F.col("symbol").isNotNull() & (F.length("symbol") > 0))
        # Compute derived fields
        .withColumn("mid_price", (F.col("bid") + F.col("ask")) / 2)
        .withColumn("spread",     F.col("ask") - F.col("bid"))
        .withColumn("spread_pct", F.col("spread") / F.col("price") * 100)
        # Filter bid-ask spread > 5% as likely bad data (real spreads are < 0.1% for large caps)
        .filter(F.col("spread_pct") < 5.0)
        .withColumn("year",  F.date_format("tick_timestamp", "yyyy"))
        .withColumn("month", F.date_format("tick_timestamp", "MM"))
        .withColumn("day",   F.date_format("tick_timestamp", "dd"))
    )
    return cleaned


def compute_z_score_anomaly(df: DataFrame) -> DataFrame:
    """
    Flag price moves more than 3 standard deviations from the rolling 20-period mean.
    Uses Spark Window functions — no UDFs, fully distributed.

    Window: ordered by tick_timestamp, partitioned by symbol.
    This is the same logic used in production anomaly detection at trading firms.
    """
    window_spec = (
        Window
        .partitionBy("symbol")
        .orderBy("tick_timestamp")
        .rowsBetween(-19, 0)   # 20-period rolling window (includes current row)
    )

    return (
        df
        .withColumn("rolling_mean", F.avg("price").over(window_spec))
        .withColumn("rolling_std",  F.stddev("price").over(window_spec))
        .withColumn(
            "price_z_score",
            F.when(
                F.col("rolling_std") > 0,
                (F.col("price") - F.col("rolling_mean")) / F.col("rolling_std")
            ).otherwise(F.lit(0.0))
        )
        .withColumn(
            "is_price_anomaly",
            F.abs(F.col("price_z_score")) > 3.0
        )
    )


def compute_vwap(df: DataFrame) -> DataFrame:
    """
    Volume-Weighted Average Price (VWAP) — standard benchmark for institutional orders.
    VWAP = Σ(price × volume) / Σ(volume) over intraday window.
    """
    intraday_window = (
        Window
        .partitionBy("symbol", "year", "month", "day")
        .orderBy("tick_timestamp")
        .rowsBetween(Window.unboundedPreceding, 0)
    )

    return (
        df
        .withColumn("cum_pv", F.sum(F.col("price") * F.col("volume")).over(intraday_window))
        .withColumn("cum_vol", F.sum("volume").over(intraday_window))
        .withColumn(
            "vwap",
            F.when(F.col("cum_vol") > 0, F.col("cum_pv") / F.col("cum_vol"))
             .otherwise(F.col("price"))
        )
        .drop("cum_pv", "cum_vol")
    )


def compute_1min_candles(clean_ticks: DataFrame) -> DataFrame:
    """
    Aggregate tick data into 1-minute OHLCV candles using window functions.

    This is the canonical OHLCV computation:
      O = first price in window
      H = max price
      L = min price
      C = last price
      V = sum of volume
    """
    # Truncate tick_timestamp to the minute boundary
    candles = (
        clean_ticks
        .withColumn("candle_ts", F.date_trunc("minute", "tick_timestamp"))
        .groupBy("symbol", "exchange", "candle_ts", "year", "month", "day")
        .agg(
            F.first("price",  ignorenulls=True).alias("open"),
            F.max("price").alias("high"),
            F.min("price").alias("low"),
            F.last("price",   ignorenulls=True).alias("close"),
            F.sum("volume").alias("volume"),
            F.avg("mid_price").alias("avg_mid_price"),
            F.avg("spread_pct").alias("avg_spread_pct"),
            F.count("*").alias("tick_count"),
        )
        .withColumn(
            "candle_return_pct",
            F.when(
                F.col("open") > 0,
                (F.col("close") - F.col("open")) / F.col("open") * 100
            ).otherwise(F.lit(0.0))
        )
        .withColumn("silver_processed_at", F.current_timestamp())
    )
    return candles


def upsert_ticks(df: DataFrame, spark: SparkSession) -> int:
    """Upsert cleaned ticks to Silver, deduped by event_id."""
    if DeltaTable.isDeltaTable(spark, SILVER_TICKS_PATH):
        table = DeltaTable.forPath(spark, SILVER_TICKS_PATH)
        (
            table.alias("t")
            .merge(df.alias("s"), "t.event_id = s.event_id")
            .whenNotMatchedInsertAll()
            .execute()
        )
    else:
        (
            df.write.format("delta").mode("overwrite")
            .partitionBy("year", "month", "day", "symbol")
            .save(SILVER_TICKS_PATH)
        )
    return df.count()


def upsert_candles(df: DataFrame, spark: SparkSession) -> int:
    """Upsert 1-min candles, keyed by (symbol, candle_ts)."""
    merge_key = "t.symbol = s.symbol AND t.candle_ts = s.candle_ts"

    if DeltaTable.isDeltaTable(spark, SILVER_CANDLES_PATH):
        table = DeltaTable.forPath(spark, SILVER_CANDLES_PATH)
        (
            table.alias("t")
            .merge(df.alias("s"), merge_key)
            .whenMatchedUpdateAll()       # Update in case new ticks arrived for same candle
            .whenNotMatchedInsertAll()
            .execute()
        )
    else:
        (
            df.write.format("delta").mode("overwrite")
            .partitionBy("year", "month", "day", "symbol")
            .save(SILVER_CANDLES_PATH)
        )
    return df.count()


def run(watermark_hours: int = 6) -> dict:
    """One Silver market tick processing cycle. Called by Airflow."""
    spark = get_spark(app_name="Silver.MarketTicks", shuffle_partitions=12)

    try:
        from datetime import datetime, timezone, timedelta
        from pyspark.sql.types import TimestampType

        cutoff = datetime.now(timezone.utc) - timedelta(hours=watermark_hours)

        bronze_df = (
            spark.read.format("delta").load(BRONZE_PATH)
            .filter(F.col("bronze_ingested_at") >= F.lit(cutoff.isoformat()).cast(TimestampType()))
        )

        deserialized = deserialize_ticks(bronze_df)
        cleaned      = clean_ticks(deserialized)
        with_zscore  = compute_z_score_anomaly(cleaned)
        with_vwap    = compute_vwap(with_zscore)
        candles      = compute_1min_candles(cleaned)

        tick_count   = upsert_ticks(with_vwap, spark)
        candle_count = upsert_candles(candles, spark)

        anomaly_count = with_vwap.filter(F.col("is_price_anomaly")).count()

        metrics = {
            "status":        "success",
            "ticks_upserted":   tick_count,
            "candles_upserted": candle_count,
            "anomalies_flagged": anomaly_count,
            "processed_at":  datetime.now(timezone.utc).isoformat(),
        }
        logger.info("Silver market run complete: %s", metrics)
        return metrics

    finally:
        spark.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    print(run())
