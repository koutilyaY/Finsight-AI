"""
feast/feature_views/sentiment_features.py

Feast FeatureView definitions for sentiment and market data.

A FeatureView is:
  - A named group of features that share an entity and data source
  - Associated with a TTL (how stale can online features be?)
  - Versioned via the Feast registry

Design principles:
  - Each FeatureView covers ONE domain (no mixing sentiment + technical indicators)
  - TTLs reflect data freshness: market features = 1 day, filings = 30 days
  - All features are typed — no string-encoded numerics

Interview talking point:
  "FeatureViews let multiple models share the same feature computation.
   The sentiment features are computed once per day and materialised to Redis.
   The XGBoost anomaly model, the LangGraph sentiment agent, and the report
   generator all read from the same Redis keys — we compute once, serve many."
"""
from datetime import timedelta
from feast import FeatureView, Field
from feast.types import String, Float32, Float64, Int64, Bool, UnixTimestamp

# Import shared definitions
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from feast.entities import symbol_entity, cik_entity, event_entity
from feast.data_sources import (
    symbol_sentiment_source,
    anomaly_signals_source,
    market_tick_stream_source,
)


# ── 1. Symbol Sentiment Features (daily grain) ────────────────────────────
symbol_sentiment_fv = FeatureView(
    name="symbol_sentiment_features",
    entities=[symbol_entity],
    ttl=timedelta(days=2),    # Online: serve if < 2 days old; older = stale
    schema=[
        # Volume
        Field(name="total_articles",      dtype=Int64,
              description="Total news articles mentioning this symbol today."),
        Field(name="positive_count",      dtype=Int64),
        Field(name="negative_count",      dtype=Int64),
        Field(name="neutral_count",       dtype=Int64),
        Field(name="source_count",        dtype=Int64,
              description="Number of distinct news sources. Higher = more reliable signal."),

        # Sentiment scores
        Field(name="avg_sentiment_score", dtype=Float32,
              description="Mean FinBERT confidence score across all articles."),
        Field(name="max_sentiment_score", dtype=Float32,
              description="Peak confidence — useful for detecting extreme events."),
        Field(name="sentiment_index",     dtype=Float32,
              description="Composite: (pos_score - neg_score) / total. Range [-1, 1]."),

        # Cross-domain features (requires Gold join with market data)
        Field(name="sentiment_price_divergence", dtype=Float32,
              description=(
                  "sentiment_index minus day_return_pct/100. "
                  "Positive = bullish sentiment despite negative price = mean-reversion signal."
              )),

        # Market context
        Field(name="day_open",       dtype=Float64),
        Field(name="day_close",      dtype=Float64),
        Field(name="day_return_pct", dtype=Float32,
              description="Intraday return: (close - open) / open * 100."),
        Field(name="day_volume",     dtype=Int64),
    ],
    source=symbol_sentiment_source,
    online=True,       # Materialise to Redis
    tags={
        "team":         "data-engineering",
        "domain":       "sentiment",
        "model_inputs": "xgboost_anomaly,langchain_sentiment_agent",
        "sla_hours":    "6",
    },
    description=(
        "Daily per-symbol sentiment aggregates from FinBERT, joined with "
        "market OHLCV. Primary feature group for the anomaly detection model."
    ),
)


# ── 2. Anomaly Signal Features (1-minute grain, real-time) ───────────────
anomaly_signal_fv = FeatureView(
    name="anomaly_signal_features",
    entities=[symbol_entity],
    ttl=timedelta(hours=4),    # Short TTL — stale intraday signals are useless
    schema=[
        # Price anomaly
        Field(name="max_z_score",         dtype=Float32,
              description="Max absolute Z-score in the 1-min candle."),
        Field(name="avg_z_score",         dtype=Float32),
        Field(name="anomaly_tick_count",  dtype=Int64,
              description="Number of ticks flagged as anomalous (|z| > 3)."),
        Field(name="anomaly_tick_ratio",  dtype=Float32,
              description="Fraction of ticks flagged: anomaly_count / total_count."),
        Field(name="is_anomaly_candidate",dtype=Bool,
              description="Composite flag: Z > 3 OR return > 2% OR intraday range > 3%."),

        # OHLCV
        Field(name="open",                dtype=Float64),
        Field(name="high",                dtype=Float64),
        Field(name="low",                 dtype=Float64),
        Field(name="close",               dtype=Float64),
        Field(name="volume",              dtype=Int64),
        Field(name="candle_return_pct",   dtype=Float32),
        Field(name="intraday_range_pct",  dtype=Float32),
        Field(name="dollar_volume",       dtype=Float64),

        # Sentiment context (from Gold join)
        Field(name="sentiment_index",     dtype=Float32),
        Field(name="articles_today",      dtype=Int64),
    ],
    source=anomaly_signals_source,
    stream_source=market_tick_stream_source,   # Push updates < 500ms
    online=True,
    tags={
        "team":         "data-engineering",
        "domain":       "anomaly",
        "model_inputs": "xgboost_anomaly,isolation_forest",
        "sla_minutes":  "5",
    },
    description=(
        "Per-symbol 1-minute anomaly features. Combines Z-score flags, "
        "volume spikes, and sentiment divergence. Direct XGBoost input."
    ),
)
