"""
real_data/features.py

Turn cached Yahoo Finance OHLCV bars into the return/volatility features that
the anomaly detector consumes, then run the (existing) Isolation Forest on the
REAL price moves.

This deliberately reuses scikit-learn's IsolationForest — the same estimator the
project's anomaly_trainer.py trains — so the anomaly component is genuinely
running on real data, not a re-implementation for show.

Everything here is real:
  - inputs are real daily/intraday prices from Yahoo
  - returns, rolling volatility and z-scores are computed from those prices
  - the model flags real days, and we can eyeball whether the flagged days line
    up with known real market events.
"""
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "market",
)

# Features computed per bar. These mirror the spirit of the Gold-table features
# used by ai_core/ml/training/anomaly_trainer.py (returns, ranges, volume, z-scores),
# but are derived directly from real prices rather than a Delta table.
FEATURE_COLUMNS = [
    "return_pct",         # bar-over-bar close return, %
    "abs_return_pct",     # magnitude of the move
    "intraday_range_pct", # (high-low)/close, %
    "return_zscore",      # return standardised on a rolling 20-bar window
    "vol_zscore",         # volume standardised on a rolling 20-bar window
    "rolling_vol_20",     # rolling std of returns (realised volatility)
]


def list_cached_tickers() -> list[str]:
    """Return the tickers present in the local cache."""
    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    return sorted(os.path.splitext(os.path.basename(f))[0] for f in files)


def load_prices(ticker: str) -> pd.DataFrame:
    """Load one ticker's cached OHLCV CSV as a clean, date-indexed frame."""
    path = os.path.join(DATA_DIR, f"{ticker}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No cached data for {ticker} at {path}. "
            f"Run: python real_data/scripts/download_market_data.py"
        )
    df = pd.read_csv(path)
    # First column is the date/datetime index written by to_csv().
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], utc=False, errors="coerce")
    df = df.rename(columns={date_col: "date"}).set_index("date")
    # Keep only numeric OHLCV; coerce anything stray to NaN then drop empty rows.
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close"])
    return df


def compute_features(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Compute real return/volatility features from an OHLCV frame.

    `window` is the rolling lookback (20 bars ~ one trading month for daily data).
    """
    out = pd.DataFrame(index=df.index)
    close = df["Close"]

    ret = close.pct_change() * 100.0
    out["return_pct"] = ret
    out["abs_return_pct"] = ret.abs()

    if "High" in df.columns and "Low" in df.columns:
        out["intraday_range_pct"] = (df["High"] - df["Low"]) / close * 100.0
    else:
        out["intraday_range_pct"] = np.nan

    # Rolling z-score of returns: how unusual is today's move vs the last `window` bars.
    roll_mean = ret.rolling(window).mean()
    roll_std = ret.rolling(window).std()
    out["return_zscore"] = (ret - roll_mean) / roll_std

    if "Volume" in df.columns:
        vol = df["Volume"].astype(float)
        v_mean = vol.rolling(window).mean()
        v_std = vol.rolling(window).std()
        out["vol_zscore"] = (vol - v_mean) / v_std
    else:
        out["vol_zscore"] = np.nan

    out["rolling_vol_20"] = ret.rolling(window).std()

    # Drop the warm-up rows where rolling stats are undefined.
    out = out.dropna(subset=["return_zscore", "rolling_vol_20"])
    return out


def run_anomaly_detection(features: pd.DataFrame, contamination: float = 0.03):
    """
    Fit the same IsolationForest estimator the project uses, on REAL features.

    Returns (scored_frame, model). The frame gains:
      - iso_score: raw decision_function (higher = more normal)
      - anomaly_score: normalised to [0,1] (higher = more anomalous)
      - is_anomaly: boolean flag from the model's contamination threshold
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    X = features[FEATURE_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        X[col] = X[col].fillna(X[col].median())

    X_scaled = StandardScaler().fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    raw = model.decision_function(X_scaled)
    pred = model.predict(X_scaled)  # -1 anomaly, 1 normal

    scored = features.copy()
    scored["iso_score"] = raw
    rng = raw.max() - raw.min()
    scored["anomaly_score"] = 1.0 - (raw - raw.min()) / rng if rng > 0 else 0.0
    scored["is_anomaly"] = pred == -1
    return scored, model


def analyze_ticker(ticker: str, contamination: float = 0.03) -> dict:
    """
    End-to-end for one ticker: load real prices -> features -> anomaly detection.
    Returns a compact summary plus the top flagged days.
    """
    prices = load_prices(ticker)
    feats = compute_features(prices)
    scored, _ = run_anomaly_detection(feats, contamination=contamination)

    flagged = scored[scored["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    top = [
        {
            "date": str(idx.date()) if hasattr(idx, "date") else str(idx),
            "return_pct": round(float(row["return_pct"]), 2),
            "return_zscore": round(float(row["return_zscore"]), 2),
            "intraday_range_pct": round(float(row["intraday_range_pct"]), 2)
                if pd.notna(row["intraday_range_pct"]) else None,
            "anomaly_score": round(float(row["anomaly_score"]), 3),
        }
        for idx, row in flagged.head(10).iterrows()
    ]

    return {
        "ticker": ticker,
        "bars_analyzed": int(len(scored)),
        "date_range": [
            str(scored.index[0].date()) if hasattr(scored.index[0], "date") else str(scored.index[0]),
            str(scored.index[-1].date()) if hasattr(scored.index[-1], "date") else str(scored.index[-1]),
        ],
        "anomalies_flagged": int(scored["is_anomaly"].sum()),
        "max_abs_return_pct": round(float(scored["abs_return_pct"].max()), 2),
        "top_flagged_days": top,
    }


def analyze_all(contamination: float = 0.03) -> dict:
    """Run anomaly detection across every cached ticker."""
    tickers = list_cached_tickers()
    if not tickers:
        raise FileNotFoundError(
            "No cached market data found. Run: "
            "python real_data/scripts/download_market_data.py"
        )
    results = {}
    for t in tickers:
        try:
            results[t] = analyze_ticker(t, contamination=contamination)
        except Exception as exc:  # keep going across the basket
            results[t] = {"ticker": t, "error": str(exc)}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "Yahoo Finance (yfinance), real prices",
        "model": "IsolationForest (sklearn), fit on real return/volatility features",
        "contamination": contamination,
        "results": results,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", help="Analyse a single ticker (default: all cached).")
    parser.add_argument("--contamination", type=float, default=0.03)
    args = parser.parse_args()

    if args.ticker:
        report = {"results": {args.ticker: analyze_ticker(args.ticker, args.contamination)}}
    else:
        report = analyze_all(args.contamination)

    print(json.dumps(report, indent=2))
