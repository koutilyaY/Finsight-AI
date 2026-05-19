"""
feast/feature_services/model_services.py

Feast FeatureService definitions — curated bundles of features for each model.

A FeatureService is like an API contract between the feature store and a consumer.
Instead of a model requesting individual features by name, it requests a named
service — making dependencies explicit and enabling impact analysis.

Benefits:
  - "Which features does xgboost_anomaly_detector need?" → check its FeatureService
  - Feast can compute lineage: "If I change sentiment_index, which models break?"
  - Versioned: bump the service version to test a new feature set without affecting prod

Interview talking point:
  "FeatureServices were the key to preventing the hidden coupling problem we had in
   early prototypes — model code directly imported feature names as strings, so a
   rename in the feature store silently broke inference at runtime. FeatureServices
   make the contract explicit and testable at deploy time, not at 3am."
"""
from feast import FeatureService

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from feast.feature_views.sentiment_features import (
    symbol_sentiment_fv,
    anomaly_signal_fv,
)


# ── XGBoost Anomaly Detector features ────────────────────────────────────
# Full feature vector for the ensemble anomaly model (XGBoost + Isolation Forest)
xgboost_anomaly_service = FeatureService(
    name="xgboost_anomaly_feature_service",
    features=[
        # Anomaly signals (real-time, 1-min grain)
        anomaly_signal_fv[[
            "max_z_score",
            "avg_z_score",
            "anomaly_tick_ratio",
            "candle_return_pct",
            "intraday_range_pct",
            "dollar_volume",
            "sentiment_index",
            "articles_today",
        ]],
        # Daily sentiment context (adds cross-day features)
        symbol_sentiment_fv[[
            "sentiment_price_divergence",
            "source_count",
            "total_articles",
            "day_return_pct",
        ]],
    ],
    description=(
        "Feature bundle for XGBoost anomaly detection model. "
        "Combines real-time 1-min signals with daily sentiment context. "
        "P99 retrieval target: < 10ms from Redis."
    ),
    tags={
        "model":   "xgboost_anomaly_v2",
        "owner":   "ml-team",
        "sla_ms":  "10",
    },
)


# ── LangGraph Sentiment Agent features ────────────────────────────────────
# Lightweight feature set for the AI sentiment agent (doesn't need intraday data)
sentiment_agent_service = FeatureService(
    name="sentiment_agent_feature_service",
    features=[
        symbol_sentiment_fv[[
            "sentiment_index",
            "total_articles",
            "positive_count",
            "negative_count",
            "avg_sentiment_score",
            "sentiment_price_divergence",
            "source_count",
            "day_return_pct",
            "day_volume",
        ]],
    ],
    description=(
        "Feature bundle for the LangGraph Sentiment Agent. "
        "Daily grain — not real-time. Used to answer: "
        "'What is the current sentiment for AAPL and how does it compare to price action?'"
    ),
    tags={
        "consumer": "langchain_sentiment_agent",
        "owner":    "ai-team",
    },
)


# ── Report Generator features (all features for comprehensive reports) ────
report_generator_service = FeatureService(
    name="report_generator_feature_service",
    features=[
        symbol_sentiment_fv,   # All sentiment features
        anomaly_signal_fv[[
            "is_anomaly_candidate",
            "max_z_score",
            "candle_return_pct",
            "dollar_volume",
        ]],
    ],
    description=(
        "Full feature bundle for the Report Generator agent. "
        "Used to generate comprehensive per-symbol daily intelligence reports."
    ),
    tags={"consumer": "report_agent"},
)
