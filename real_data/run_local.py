"""
real_data/run_local.py

Zero-infra entry point: runs the whole real-data analysis locally, no Docker,
no Kafka, no cloud. It:

  1. Ensures a real market-data cache exists (downloads if missing).
  2. Runs Isolation Forest anomaly detection on real price moves and reports
     what it flagged.
  3. (unless --skip-sentiment) evaluates FinBERT against the Financial
     PhraseBank real labels and reports real accuracy / macro-F1.

Usage:
    python real_data/run_local.py                    # full run
    python real_data/run_local.py --skip-sentiment   # anomaly only (fast)
    python real_data/run_local.py --sentiment-limit 500   # quick sentiment sample
    python real_data/run_local.py --json report.json      # also write JSON

Everything reported is real. The only synthetic thing in the platform is the
replay *timing* (see real_data/replay.py), which is not exercised here.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from real_data import features as feat_mod  # noqa: E402


def ensure_data():
    """Download the default basket if the cache is empty."""
    tickers = feat_mod.list_cached_tickers()
    if tickers:
        return tickers
    print("No cached market data found — pulling the default basket from Yahoo Finance...")
    from real_data.scripts.download_market_data import download, DEFAULT_TICKERS
    download(DEFAULT_TICKERS, period="2y", interval="1d")
    return feat_mod.list_cached_tickers()


def print_anomaly_summary(report: dict) -> None:
    print("\n" + "=" * 68)
    print("ANOMALY DETECTION on REAL prices (IsolationForest, Yahoo Finance)")
    print("=" * 68)
    for ticker, res in report["results"].items():
        if "error" in res:
            print(f"\n{ticker}: ERROR — {res['error']}")
            continue
        print(f"\n{ticker}: {res['bars_analyzed']} bars "
              f"({res['date_range'][0]} -> {res['date_range'][1]}), "
              f"{res['anomalies_flagged']} days flagged, "
              f"max |move| {res['max_abs_return_pct']}%")
        for d in res["top_flagged_days"][:5]:
            print(f"    {d['date']}  ret={d['return_pct']:>7.2f}%  "
                  f"z={d['return_zscore']:>6.2f}  score={d['anomaly_score']:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-sentiment", action="store_true",
                        help="Skip the FinBERT/PhraseBank evaluation (much faster).")
    parser.add_argument("--sentiment-limit", type=int, default=None,
                        help="Evaluate only the first N PhraseBank sentences.")
    parser.add_argument("--contamination", type=float, default=0.03)
    parser.add_argument("--json", help="Also write the full report to this path.")
    args = parser.parse_args()

    full_report = {}

    # 1 + 2: real market data + anomaly detection
    ensure_data()
    anomaly_report = feat_mod.analyze_all(contamination=args.contamination)
    full_report["anomaly"] = anomaly_report
    print_anomaly_summary(anomaly_report)

    # 3: FinBERT vs real PhraseBank labels
    if not args.skip_sentiment:
        from real_data import sentiment_eval
        sent = sentiment_eval.run(limit=args.sentiment_limit)
        full_report["sentiment"] = sent
        print("\n" + "=" * 68)
        print("FinBERT vs Financial PhraseBank (REAL human labels)")
        print("=" * 68)
        print(f"  sentences   : {sent['n']}")
        print(f"  accuracy    : {sent['accuracy']}")
        print(f"  macro-F1    : {sent['macro_f1']}")
        print(f"  weighted-F1 : {sent['weighted_f1']}")
        print(f"  per-class F1: {sent['per_class_f1']}")
    else:
        print("\n(sentiment evaluation skipped)")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(full_report, f, indent=2)
        print(f"\nFull report written to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
