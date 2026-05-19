"""
pipelines/materialise_features.py

Feature Materialisation Pipeline — reads Gold Delta tables and writes
feature bundles to Redis for sub-millisecond online serving.

Two materialisation modes:
  1. Batch (via Feast):  feast.materialize_incremental() for daily features
  2. Direct (custom):    Read Gold → compute bundles → write Redis directly
                         Used for custom aggregations Feast can't express natively

Why both modes?
  Feast materialisation handles point-in-time correctness and registry
  tracking, but has overhead per entity. For intraday features where we
  push 500+ symbol × feature combinations, direct Redis pipeline writes
  are 10× faster.

Schedule: Run every 5 minutes via Airflow (same DAG as Silver → Gold).
Triggered by: Airflow 'notify_ai_layer' task publishes to 'pipeline_events';
              this job subscribes and runs on receipt.

Interview talking point:
  "The materialisation step is what closes the training-serving gap. Without
   it, the XGBoost model trains on Gold Delta features but the inference
   endpoint re-computes features on-the-fly with different aggregation windows.
   Feast ensures both use exactly the same feature values by reading from
   the same materialised snapshot in Redis."
"""
import logging
import os
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import pandas as pd

logger = logging.getLogger("finsight.materialise")

# ── Environment ──────────────────────────────────────────────────────────────
GOLD_BASE   = os.environ.get("GOLD_PATH",   "s3a://finsight-gold")
REDIS_URL   = os.environ.get("REDIS_URL",   "redis://localhost:6379")
FEAST_REPO  = os.environ.get("FEAST_REPO",  "/app/feast")

# Default TTLs (seconds)
DAILY_FEATURE_TTL    = 86_400 * 2     # 2 days
INTRADAY_FEATURE_TTL = 3_600 * 4      # 4 hours


# ── Feast batch materialisation ──────────────────────────────────────────────

def feast_materialize_incremental(lookback_hours: int = 24) -> dict:
    """
    Use Feast to materialise all FeatureViews incrementally.
    Feast handles: point-in-time join, entity key serialisation, Redis writes.

    This is the production-recommended path for daily features.
    """
    import feast

    store = feast.FeatureStore(repo_path=FEAST_REPO)
    end_date   = datetime.now(timezone.utc)
    start_date = end_date - timedelta(hours=lookback_hours)

    logger.info(
        "Feast materialise: %s → %s",
        start_date.isoformat(), end_date.isoformat()
    )

    t0 = time.monotonic()
    store.materialize_incremental(end_date=end_date)
    elapsed = time.monotonic() - t0

    stats = {
        "mode":     "feast_incremental",
        "elapsed_s": round(elapsed, 2),
        "end_date": end_date.isoformat(),
    }
    logger.info("Feast materialisation complete: %s", stats)
    return stats


# ── Direct Redis materialisation (faster for high-cardinality intraday) ──────

def materialise_sentiment_bundle_direct(spark=None) -> dict:
    """
    Read Gold symbol_sentiment table → compute feature bundles → write to Redis.

    Bypasses Feast for speed (no Feast overhead per entity).
    Writes complete feature dicts as Redis Hashes — one HSET per symbol.

    Returns: stats dict with symbol count, write count, P99 latency.
    """
    from redis/client.redis_client import get_redis_client

    t0 = time.monotonic()

    # Load Gold table
    gold_df = _load_gold_sentiment(spark)
    if gold_df is None or gold_df.empty:
        logger.warning("Gold sentiment table is empty — skipping materialisation")
        return {"status": "skipped", "reason": "empty_gold_table"}

    client = get_redis_client()
    written = 0
    errors  = 0
    latencies = []

    for _, row in gold_df.iterrows():
        symbol = row.get("symbol")
        if not symbol:
            continue

        bundle = {
            "total_articles":            int(row.get("total_articles", 0) or 0),
            "positive_count":            int(row.get("positive_count", 0) or 0),
            "negative_count":            int(row.get("negative_count", 0) or 0),
            "neutral_count":             int(row.get("neutral_count", 0) or 0),
            "source_count":              int(row.get("source_count", 0) or 0),
            "avg_sentiment_score":       float(row.get("avg_sentiment_score", 0.5) or 0.5),
            "max_sentiment_score":       float(row.get("max_sentiment_score", 0.5) or 0.5),
            "sentiment_index":           float(row.get("sentiment_index", 0) or 0),
            "sentiment_price_divergence":float(row.get("sentiment_price_divergence", 0) or 0),
            "day_open":                  float(row.get("day_open", 0) or 0),
            "day_close":                 float(row.get("day_close", 0) or 0),
            "day_return_pct":            float(row.get("day_return_pct", 0) or 0),
            "day_volume":                int(row.get("day_volume", 0) or 0),
            "materialised_at":           datetime.now(timezone.utc).isoformat(),
        }

        t_write = time.monotonic()
        ok = client.set_feature_bundle(
            symbol=symbol,
            service_name="sentiment_agent_feature_service",
            features=bundle,
            ttl=DAILY_FEATURE_TTL,
        )
        latencies.append((time.monotonic() - t_write) * 1000)

        if ok:
            written += 1
        else:
            errors += 1

    elapsed = time.monotonic() - t0
    p99_ms = sorted(latencies)[int(len(latencies) * 0.99)] if latencies else 0

    stats = {
        "mode":          "direct_redis",
        "symbols_total": len(gold_df),
        "written":       written,
        "errors":        errors,
        "elapsed_s":     round(elapsed, 2),
        "p99_write_ms":  round(p99_ms, 2),
    }
    logger.info("Direct materialisation complete: %s", stats)
    return stats


def materialise_anomaly_bundle_direct(spark=None) -> dict:
    """
    Read Gold anomaly_signals (latest candle per symbol) → Redis.
    Intraday — called every 5 minutes during market hours.
    """
    from redis.client.redis_client import get_redis_client

    gold_df = _load_latest_anomaly_signals(spark)
    if gold_df is None or gold_df.empty:
        return {"status": "skipped", "reason": "empty_anomaly_table"}

    client = get_redis_client()
    written = 0

    for _, row in gold_df.iterrows():
        symbol = row.get("symbol")
        if not symbol:
            continue

        bundle = {
            "max_z_score":         float(row.get("max_z_score", 0) or 0),
            "avg_z_score":         float(row.get("avg_z_score", 0) or 0),
            "anomaly_tick_count":  int(row.get("anomaly_tick_count", 0) or 0),
            "anomaly_tick_ratio":  float(row.get("anomaly_tick_ratio", 0) or 0),
            "is_anomaly_candidate":bool(row.get("is_anomaly_candidate", False)),
            "open":                float(row.get("open", 0) or 0),
            "high":                float(row.get("high", 0) or 0),
            "low":                 float(row.get("low", 0) or 0),
            "close":               float(row.get("close", 0) or 0),
            "volume":              int(row.get("volume", 0) or 0),
            "candle_return_pct":   float(row.get("candle_return_pct", 0) or 0),
            "intraday_range_pct":  float(row.get("intraday_range_pct", 0) or 0),
            "dollar_volume":       float(row.get("dollar_volume", 0) or 0),
            "sentiment_index":     float(row.get("sentiment_index", 0) or 0),
            "articles_today":      int(row.get("articles_today", 0) or 0),
            "materialised_at":     datetime.now(timezone.utc).isoformat(),
        }
        if client.set_feature_bundle(
            symbol=symbol,
            service_name="xgboost_anomaly_feature_service",
            features=bundle,
            ttl=INTRADAY_FEATURE_TTL,
        ):
            written += 1

    return {"status": "success", "written": written, "symbols": len(gold_df)}


# ── Gold table loaders ────────────────────────────────────────────────────────

def _load_gold_sentiment(spark=None) -> Optional[pd.DataFrame]:
    """Load the latest row per symbol from Gold sentiment table."""
    try:
        if spark is None:
            import sys
            sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
            from config.spark_session import get_spark
            spark = get_spark("Materialise.Sentiment", master="local[2]")

        from pyspark.sql import functions as F
        from pyspark.sql.window import Window

        df = spark.read.format("delta").load(f"{GOLD_BASE}/symbol_sentiment")

        # Latest row per symbol (max event_date)
        window = Window.partitionBy("symbol").orderBy(F.col("event_date").desc())
        latest = (
            df
            .withColumn("_rank", F.rank().over(window))
            .filter(F.col("_rank") == 1)
            .drop("_rank")
        )
        return latest.toPandas()

    except Exception as exc:
        logger.error("Failed to load Gold sentiment: %s", exc, exc_info=True)
        return None


def _load_latest_anomaly_signals(spark=None) -> Optional[pd.DataFrame]:
    """Load the latest 1-min candle per symbol from Gold anomaly signals."""
    try:
        if spark is None:
            import sys
            sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
            from config.spark_session import get_spark
            spark = get_spark("Materialise.Anomaly", master="local[2]")

        from pyspark.sql import functions as F
        from pyspark.sql.window import Window

        df = spark.read.format("delta").load(f"{GOLD_BASE}/anomaly_signals")
        window = Window.partitionBy("symbol").orderBy(F.col("candle_ts").desc())
        latest = (
            df
            .withColumn("_rank", F.rank().over(window))
            .filter(F.col("_rank") == 1)
            .drop("_rank")
        )
        return latest.toPandas()

    except Exception as exc:
        logger.error("Failed to load Gold anomaly signals: %s", exc, exc_info=True)
        return None


# ── Main entry point ──────────────────────────────────────────────────────────

def run(mode: str = "full") -> dict:
    """
    Run one materialisation cycle.
    Called by Airflow 'materialise_features' task after Gold dbt models complete.

    mode: 'full'     → Feast incremental + direct Redis for intraday
          'intraday' → Direct Redis only (sentiment + anomaly bundles)
          'feast'    → Feast incremental only
    """
    results = {}

    if mode in ("full", "intraday"):
        results["sentiment"] = materialise_sentiment_bundle_direct()
        results["anomaly"]   = materialise_anomaly_bundle_direct()

    if mode in ("full", "feast"):
        results["feast"] = feast_materialize_incremental()

    logger.info("Materialisation run complete: %s", results)
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "intraday", "feast"], default="intraday")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    print(run(args.mode))
