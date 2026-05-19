"""
tests/test_silver_market.py

Unit tests for Silver market tick transformations.

Uses PySpark in local mode — no cluster, no Kafka, no Delta Lake.
Tests the pure transform logic in isolation.

Run:
    pytest tests/test_silver_market.py -v

These tests are what you show in a FAANG interview to demonstrate
that your pipeline logic is verified, not just "I ran it and it worked."
"""
import pytest
from datetime import datetime, timezone
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    LongType, TimestampType, BooleanType
)

# Patch environment before importing (no real Kafka/MinIO needed)
import os
os.environ.setdefault("S3_ENDPOINT",              "http://localhost:9000")
os.environ.setdefault("KAFKA_BOOTSTRAP_SERVERS",  "localhost:9092")
os.environ.setdefault("SCHEMA_REGISTRY_URL",      "http://localhost:8081")
os.environ.setdefault("BRONZE_PATH", "/tmp/finsight_test/bronze")
os.environ.setdefault("SILVER_PATH", "/tmp/finsight_test/silver")


@pytest.fixture(scope="module")
def spark():
    """Local Spark session for unit tests — no cluster needed."""
    session = (
        SparkSession.builder
        .appName("FinSight.Test.Silver.Market")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


TICK_SCHEMA = StructType([
    StructField("event_id",       StringType(),  False),
    StructField("symbol",         StringType(),  False),
    StructField("price",          DoubleType(),  False),
    StructField("volume",         LongType(),    False),
    StructField("bid",            DoubleType(),  False),
    StructField("ask",            DoubleType(),  False),
    StructField("change_pct",     DoubleType(),  False),
    StructField("market_cap",     DoubleType(),  True),
    StructField("tick_timestamp", TimestampType(), False),
    StructField("exchange",       StringType(),  False),
    StructField("bronze_ingested_at", TimestampType(), False),
])


def make_tick(spark, overrides: dict = None) -> object:
    """Build a single test tick with sensible defaults."""
    from datetime import datetime, timezone

    defaults = {
        "event_id":       "test-001",
        "symbol":         "AAPL",
        "price":          182.50,
        "volume":         1_000_000,
        "bid":            182.48,
        "ask":            182.52,
        "change_pct":     0.45,
        "market_cap":     2_800_000_000_000.0,
        "tick_timestamp": datetime(2024, 1, 15, 14, 30, 0, tzinfo=timezone.utc),
        "exchange":       "NASDAQ",
        "bronze_ingested_at": datetime(2024, 1, 15, 14, 30, 5, tzinfo=timezone.utc),
    }
    if overrides:
        defaults.update(overrides)

    return spark.createDataFrame([defaults], schema=TICK_SCHEMA)


class TestCleanTicks:
    """Test the clean_ticks transform."""

    def test_valid_tick_passes_through(self, spark):
        from silver.market_silver import clean_ticks
        df = make_tick(spark)
        cleaned = clean_ticks(df)
        assert cleaned.count() == 1

    def test_negative_price_filtered(self, spark):
        from silver.market_silver import clean_ticks
        df = make_tick(spark, {"price": -1.0})
        cleaned = clean_ticks(df)
        assert cleaned.count() == 0

    def test_zero_price_filtered(self, spark):
        from silver.market_silver import clean_ticks
        df = make_tick(spark, {"price": 0.0})
        cleaned = clean_ticks(df)
        assert cleaned.count() == 0

    def test_bid_ask_inversion_filtered(self, spark):
        """Bid > Ask is a data error — filter it."""
        from silver.market_silver import clean_ticks
        df = make_tick(spark, {"bid": 183.0, "ask": 182.0})
        cleaned = clean_ticks(df)
        assert cleaned.count() == 0

    def test_large_spread_filtered(self, spark):
        """Spread > 5% of price = bad data for large-cap stocks."""
        from silver.market_silver import clean_ticks
        # 182.50 price, spread = 20 → spread_pct ≈ 10.9% → filtered
        df = make_tick(spark, {"bid": 172.0, "ask": 192.0})
        cleaned = clean_ticks(df)
        assert cleaned.count() == 0

    def test_mid_price_computed_correctly(self, spark):
        from silver.market_silver import clean_ticks
        df = make_tick(spark, {"bid": 182.0, "ask": 183.0})
        cleaned = clean_ticks(df)
        mid = cleaned.select("mid_price").first()["mid_price"]
        assert abs(mid - 182.5) < 0.001

    def test_spread_pct_computed_correctly(self, spark):
        from silver.market_silver import clean_ticks
        df = make_tick(spark, {"price": 100.0, "bid": 99.5, "ask": 100.5})
        cleaned = clean_ticks(df)
        spread_pct = cleaned.select("spread_pct").first()["spread_pct"]
        assert abs(spread_pct - 1.0) < 0.001   # (100.5 - 99.5) / 100 * 100 = 1%

    def test_partition_columns_added(self, spark):
        from silver.market_silver import clean_ticks
        df = make_tick(spark)
        cleaned = clean_ticks(df)
        assert "year" in cleaned.columns
        assert "month" in cleaned.columns
        assert "day" in cleaned.columns
        row = cleaned.first()
        assert row["year"] == "2024"
        assert row["month"] == "01"
        assert row["day"] == "15"


class TestZScoreAnomaly:
    """Test the rolling Z-score anomaly detection."""

    def _make_tick_series(self, spark, prices: list[float], symbol: str = "AAPL"):
        """Create a multi-row tick DataFrame with sequential timestamps."""
        from datetime import datetime, timezone, timedelta
        base_ts = datetime(2024, 1, 15, 14, 0, 0, tzinfo=timezone.utc)
        rows = []
        for i, price in enumerate(prices):
            rows.append({
                "event_id":       f"test-{i:04d}",
                "symbol":         symbol,
                "price":          price,
                "volume":         1_000_000,
                "bid":            price - 0.01,
                "ask":            price + 0.01,
                "change_pct":     0.0,
                "market_cap":     None,
                "tick_timestamp": base_ts + timedelta(minutes=i),
                "exchange":       "NASDAQ",
                "bronze_ingested_at": base_ts + timedelta(minutes=i, seconds=5),
            })
        return spark.createDataFrame(rows, schema=TICK_SCHEMA)

    def test_normal_prices_not_flagged(self, spark):
        """Small price variations should not be anomalies."""
        from silver.market_silver import clean_ticks, compute_z_score_anomaly
        # Prices hovering around 100 with tiny noise
        prices = [100 + (i % 3) * 0.01 for i in range(25)]
        df = self._make_tick_series(spark, prices)
        cleaned = clean_ticks(df)
        with_z = compute_z_score_anomaly(cleaned)
        anomalies = with_z.filter(F.col("is_price_anomaly")).count()
        assert anomalies == 0, f"Expected 0 anomalies, got {anomalies}"

    def test_spike_price_flagged(self, spark):
        """A sudden 10% price spike should be flagged as anomaly."""
        from silver.market_silver import clean_ticks, compute_z_score_anomaly
        # 20 normal ticks then a sudden spike
        prices = [100.0] * 20 + [110.0]  # 10% spike
        df = self._make_tick_series(spark, prices)
        cleaned = clean_ticks(df)
        with_z = compute_z_score_anomaly(cleaned)
        # The last row should be flagged
        last_row = with_z.orderBy(F.col("tick_timestamp").desc()).first()
        assert last_row["is_price_anomaly"] is True
        assert last_row["price_z_score"] > 3.0

    def test_z_score_requires_window(self, spark):
        """First few rows have insufficient window data — z_score should be 0."""
        from silver.market_silver import clean_ticks, compute_z_score_anomaly
        # Only 3 rows — window hasn't accumulated enough data
        prices = [100.0, 100.5, 101.0]
        df = self._make_tick_series(spark, prices)
        cleaned = clean_ticks(df)
        with_z = compute_z_score_anomaly(cleaned)
        # With std_dev near 0 or null, z_score should default to 0
        first_row = with_z.orderBy("tick_timestamp").first()
        assert first_row["price_z_score"] == 0.0

    def test_independent_per_symbol(self, spark):
        """Z-score windows must be independent per symbol."""
        from silver.market_silver import clean_ticks, compute_z_score_anomaly
        # AAPL normal, MSFT spike — should only flag MSFT
        aapl_prices = [100.0] * 21
        msft_prices = [200.0] * 20 + [220.0]   # 10% spike

        aapl_df = self._make_tick_series(spark, aapl_prices, "AAPL")
        msft_df = self._make_tick_series(spark, msft_prices, "MSFT")

        combined = aapl_df.union(msft_df)
        cleaned = clean_ticks(combined)
        with_z = compute_z_score_anomaly(cleaned)

        aapl_anomalies = with_z.filter(
            (F.col("symbol") == "AAPL") & F.col("is_price_anomaly")
        ).count()
        msft_anomalies = with_z.filter(
            (F.col("symbol") == "MSFT") & F.col("is_price_anomaly")
        ).count()

        assert aapl_anomalies == 0
        assert msft_anomalies >= 1


class TestOHLCVCandles:
    """Test the 1-minute OHLCV candle aggregation."""

    def test_candle_aggregation_single_minute(self, spark):
        """All ticks in the same minute should produce one candle."""
        from silver.market_silver import clean_ticks, compute_1min_candles
        from datetime import datetime, timezone, timedelta

        base_ts = datetime(2024, 1, 15, 14, 30, 0, tzinfo=timezone.utc)
        rows = []
        prices = [180.0, 182.5, 179.0, 181.0]   # open, high, low, close
        for i, price in enumerate(prices):
            rows.append({
                "event_id": f"candle-{i}",
                "symbol": "AAPL",
                "price": price,
                "volume": 1_000,
                "bid": price - 0.01,
                "ask": price + 0.01,
                "change_pct": 0.0,
                "market_cap": None,
                "tick_timestamp": base_ts + timedelta(seconds=i * 10),
                "exchange": "NASDAQ",
                "bronze_ingested_at": base_ts + timedelta(seconds=i * 10 + 1),
            })

        df = spark.createDataFrame(rows, schema=TICK_SCHEMA)
        cleaned = clean_ticks(df)
        candles = compute_1min_candles(cleaned)

        assert candles.count() == 1

        candle = candles.first()
        assert candle["open"]   == 180.0
        assert candle["high"]   == 182.5
        assert candle["low"]    == 179.0
        assert candle["close"]  == 181.0
        assert candle["volume"] == 4_000

    def test_two_minutes_two_candles(self, spark):
        """Ticks spanning two minutes should produce two separate candles."""
        from silver.market_silver import clean_ticks, compute_1min_candles
        from datetime import datetime, timezone, timedelta

        base = datetime(2024, 1, 15, 14, 30, 0, tzinfo=timezone.utc)
        rows = []
        for i in range(4):
            rows.append({
                "event_id": f"two-{i}",
                "symbol": "AAPL",
                "price": 180.0 + i,
                "volume": 500,
                "bid": 179.9 + i,
                "ask": 180.1 + i,
                "change_pct": 0.0,
                "market_cap": None,
                # First 2 ticks in minute :30, next 2 in minute :31
                "tick_timestamp": base + timedelta(minutes=i // 2, seconds=i % 2 * 15),
                "exchange": "NASDAQ",
                "bronze_ingested_at": base + timedelta(minutes=i // 2, seconds=i % 2 * 15 + 1),
            })

        df = spark.createDataFrame(rows, schema=TICK_SCHEMA)
        cleaned = clean_ticks(df)
        candles = compute_1min_candles(cleaned)

        assert candles.count() == 2
