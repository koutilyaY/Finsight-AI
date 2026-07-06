"""
Tests for the real-data path.

These are deliberately lightweight and offline: they synthesise a tiny OHLCV
frame in-memory and check that feature computation and anomaly detection run
and flag an obvious injected spike. They do NOT hit the network, so they run
in CI without a Yahoo connection or the FinBERT download.

(The genuinely real numbers — the yfinance pull, the FinBERT/PhraseBank
accuracy — are produced by real_data/run_local.py against live data, which is
the honest place for them. These tests only guard the plumbing.)
"""
import numpy as np
import pandas as pd
import pytest


def _synthetic_ohlcv(n=120, seed=0):
    """Build a small, well-behaved OHLCV frame with one injected spike."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    returns = rng.normal(0, 0.01, n)
    returns[80] = 0.18  # inject an obvious +18% day
    close = 100 * np.cumprod(1 + returns)
    df = pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n),
        },
        index=dates,
    )
    return df


def test_compute_features_shapes():
    from real_data.features import compute_features, FEATURE_COLUMNS

    df = _synthetic_ohlcv()
    feats = compute_features(df)
    assert not feats.empty
    for col in FEATURE_COLUMNS:
        assert col in feats.columns
    # No NaNs left in the columns the model uses (after warm-up drop).
    assert feats["return_zscore"].notna().all()


def test_anomaly_detection_flags_injected_spike():
    from real_data.features import compute_features, run_anomaly_detection

    df = _synthetic_ohlcv()
    feats = compute_features(df)
    scored, model = run_anomaly_detection(feats, contamination=0.05)

    assert "is_anomaly" in scored.columns
    assert "anomaly_score" in scored.columns
    # The injected +18% day should be among the flagged anomalies.
    flagged = scored[scored["is_anomaly"]]
    assert len(flagged) >= 1
    assert flagged["abs_return_pct"].max() > 10


def test_evaluate_metrics_perfect_case():
    from real_data.sentiment_eval import evaluate

    gold = ["positive", "negative", "neutral", "positive"]
    pred = ["positive", "negative", "neutral", "positive"]
    m = evaluate(gold, pred)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["n"] == 4


def test_evaluate_metrics_handles_errors():
    from real_data.sentiment_eval import evaluate

    gold = ["positive", "negative", "neutral", "positive"]
    pred = ["negative", "negative", "neutral", "positive"]
    m = evaluate(gold, pred)
    assert m["n"] == 4
    assert 0.0 <= m["accuracy"] <= 1.0
    assert m["accuracy"] == 0.75


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.exit(pytest.main([__file__, "-v"]))
