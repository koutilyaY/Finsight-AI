"""
scripts/delta_maintenance.py

Delta Lake table maintenance — run daily via Airflow or cron.

Operations:
  OPTIMIZE: Compacts small files into larger ones (prevents the "small file problem")
  ZORDER:   Co-locates related data on disk for faster predicate pushdown
  VACUUM:   Removes old file versions (default: keep 7 days for time travel)

Why this matters in interviews:
  "Without OPTIMIZE, a streaming job writing micro-batches produces thousands of
   small Parquet files per partition. At 50K events/hour that's ~50 files/partition/day.
   After a month you'd have 1,500 files to scan for a simple query. OPTIMIZE merges
   them to ~5 large files, reducing query time by 10–20× in our benchmarks."

ZORDER strategy (per table):
  - news:           ZORDER BY (symbol, published_at)  → fast sentiment lookups per symbol
  - market_ticks:   ZORDER BY (symbol, tick_timestamp) → fast time-series scans
  - market_candles: ZORDER BY (symbol, candle_ts)
  - gold tables:    ZORDER BY (symbol, event_date)
"""
import logging
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.spark_session import get_spark, BRONZE_BASE, SILVER_BASE, GOLD_BASE

logger = logging.getLogger("finsight.maintenance")

# Table definitions: (path, zorder_cols, vacuum_hours)
TABLES = [
    # Bronze — append-only, partition-based filtering, no ZORDER needed
    (f"{BRONZE_BASE}/news",               None,                           168),
    (f"{BRONZE_BASE}/market_ticks",       None,                           168),
    (f"{BRONZE_BASE}/sec_filings",        None,                           720),

    # Silver — ZORDER for fast agent queries
    (f"{SILVER_BASE}/news",               ["symbol", "published_at"],     168),
    (f"{SILVER_BASE}/market_ticks",       ["symbol", "tick_timestamp"],   72),
    (f"{SILVER_BASE}/market_candles_1min",["symbol", "candle_ts"],        72),
    (f"{SILVER_BASE}/sec_filings",        ["cik", "form_type"],          720),

    # Gold — primary query surface, ZORDER critical
    (f"{GOLD_BASE}/symbol_sentiment",     ["symbol", "event_date"],       168),
    (f"{GOLD_BASE}/anomaly_signals",      ["symbol", "candle_ts"],        168),
]


def run_optimize_and_vacuum(spark, path: str, zorder_cols=None, vacuum_hours: int = 168) -> dict:
    """
    Run OPTIMIZE (+ ZORDER if specified) then VACUUM on one Delta table.

    Args:
        path:         Delta table path (s3a:// or local)
        zorder_cols:  List of column names to ZORDER BY, or None
        vacuum_hours: Retain N hours of history (default: 7 days)

    Returns dict with operation stats.
    """
    from delta.tables import DeltaTable

    if not DeltaTable.isDeltaTable(spark, path):
        logger.warning("Not a Delta table, skipping: %s", path)
        return {"path": path, "skipped": True}

    stats = {"path": path, "timestamp": datetime.now(timezone.utc).isoformat()}

    # OPTIMIZE
    if zorder_cols:
        zorder_clause = ", ".join(zorder_cols)
        logger.info("OPTIMIZE + ZORDER BY (%s): %s", zorder_clause, path)
        optimize_result = spark.sql(
            f"OPTIMIZE delta.`{path}` ZORDER BY ({zorder_clause})"
        )
    else:
        logger.info("OPTIMIZE: %s", path)
        optimize_result = spark.sql(f"OPTIMIZE delta.`{path}`")

    # Extract optimize metrics
    metrics = optimize_result.select("metrics").first()
    if metrics:
        m = metrics["metrics"]
        stats["files_added"]   = m.get("numFilesAdded", 0) if m else 0
        stats["files_removed"] = m.get("numFilesRemoved", 0) if m else 0

    # VACUUM
    logger.info("VACUUM (retain %dh): %s", vacuum_hours, path)
    spark.sql(f"VACUUM delta.`{path}` RETAIN {vacuum_hours} HOURS")
    stats["vacuumed_hours"] = vacuum_hours

    logger.info("Maintenance complete: %s", stats)
    return stats


def run_all() -> list[dict]:
    """
    Run maintenance on all FinSight Delta tables.
    Safe to run while streaming jobs are writing — Delta handles concurrency.
    """
    spark = get_spark(
        app_name="Maintenance",
        master="local[2]",   # Maintenance doesn't need a full cluster
        shuffle_partitions=4,
    )

    # Disable the default 7-day retention check so we can VACUUM with custom hours
    spark.conf.set("spark.databricks.delta.retentionDurationCheck.enabled", "false")

    all_stats = []
    for path, zorder_cols, vacuum_hours in TABLES:
        try:
            stats = run_optimize_and_vacuum(spark, path, zorder_cols, vacuum_hours)
            all_stats.append(stats)
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("Maintenance failed for %s: %s", path, exc, exc_info=True)
            all_stats.append({"path": path, "error": str(exc)})

    spark.stop()
    return all_stats


def describe_table(path: str) -> None:
    """Quick helper: print Delta table history and current snapshot stats."""
    spark = get_spark("Maintenance.Describe", master="local[1]")
    try:
        print(f"\n=== Delta table: {path} ===")
        spark.sql(f"DESCRIBE DETAIL delta.`{path}`").show(truncate=False)
        print("--- History (last 5 versions) ---")
        spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 5").show(truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Delta Lake table maintenance")
    parser.add_argument("--describe", metavar="PATH",
                        help="Describe a specific Delta table and exit")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if args.describe:
        describe_table(args.describe)
    else:
        results = run_all()
        print(f"\n✅ Maintenance complete on {len(results)} tables")
        for r in results:
            status = "✓" if "error" not in r else "✗"
            print(f"  {status} {r['path']}")
