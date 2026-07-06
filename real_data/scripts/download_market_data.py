"""
Download real market data from Yahoo Finance and cache it under data/.

No API key required — yfinance scrapes the public Yahoo Finance endpoints.

Usage:
    python real_data/scripts/download_market_data.py            # default basket, ~2y daily
    python real_data/scripts/download_market_data.py --period 5y
    python real_data/scripts/download_market_data.py --tickers AAPL MSFT NVDA
    python real_data/scripts/download_market_data.py --interval 1h --period 60d

Output:
    data/market/<TICKER>.csv   one file per ticker (OHLCV, date-indexed)
    data/market/_manifest.json download metadata (tickers, range, row counts)

The data/ directory is gitignored, so the CSVs never get committed. This
script is what is kept in the repo; anyone can regenerate the cache by
running it. The numbers reported downstream are computed from whatever this
script actually pulled.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

# A small, recognisable basket: seven large caps across sectors plus the
# S&P 500 index (^GSPC). Enough variety to see real volatility spikes without
# hammering Yahoo.
DEFAULT_TICKERS = [
    "AAPL",   # tech / hardware
    "MSFT",   # tech / software
    "NVDA",   # semiconductors (very volatile — good anomaly candidate)
    "AMZN",   # consumer / cloud
    "JPM",    # financials
    "XOM",    # energy
    "TSLA",   # autos (very volatile)
    "^GSPC",  # S&P 500 index (market benchmark)
]

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "market",
)


def _safe_name(ticker: str) -> str:
    """^GSPC -> GSPC so it is a clean filename."""
    return ticker.lstrip("^").replace("/", "_")


def download(tickers, period: str, interval: str) -> dict:
    import yfinance as yf
    import pandas as pd  # noqa: F401  (yfinance returns a DataFrame)

    os.makedirs(DATA_DIR, exist_ok=True)

    manifest = {
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "source": "Yahoo Finance via yfinance",
        "period": period,
        "interval": interval,
        "tickers": {},
    }

    for ticker in tickers:
        print(f"  fetching {ticker} ...", end=" ", flush=True)
        df = yf.download(
            ticker,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
        if df is None or df.empty:
            print("EMPTY (skipped)")
            manifest["tickers"][ticker] = {"rows": 0, "error": "empty response"}
            continue

        # yfinance can return a MultiIndex on the columns for a single ticker;
        # flatten it so the CSV has plain OHLCV headers.
        if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
            df.columns = df.columns.get_level_values(0)

        out_path = os.path.join(DATA_DIR, f"{_safe_name(ticker)}.csv")
        df.to_csv(out_path)
        first = str(df.index[0].date()) if hasattr(df.index[0], "date") else str(df.index[0])
        last = str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1])
        manifest["tickers"][ticker] = {
            "rows": int(len(df)),
            "first": first,
            "last": last,
            "file": os.path.relpath(out_path, os.getcwd()),
        }
        print(f"{len(df)} rows ({first} -> {last})")

    manifest_path = os.path.join(DATA_DIR, "_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                        help="Tickers to pull (default: the built-in basket).")
    parser.add_argument("--period", default="2y",
                        help="History length: 1mo, 6mo, 1y, 2y, 5y, max (default 2y).")
    parser.add_argument("--interval", default="1d",
                        help="Bar size: 1d, 1h, 30m, ... (default 1d). "
                             "Intraday intervals are limited to ~60 days by Yahoo.")
    args = parser.parse_args()

    print(f"Downloading {len(args.tickers)} tickers "
          f"(period={args.period}, interval={args.interval}) from Yahoo Finance")
    try:
        manifest = download(args.tickers, args.period, args.interval)
    except ImportError:
        print("\nyfinance is not installed. Install it with:\n"
              "    pip install -r real_data/requirements.txt", file=sys.stderr)
        return 1

    total_rows = sum(t.get("rows", 0) for t in manifest["tickers"].values())
    ok = sum(1 for t in manifest["tickers"].values() if t.get("rows", 0) > 0)
    print(f"\nDone. {ok}/{len(args.tickers)} tickers, {total_rows} total rows.")
    print(f"Cached under: {DATA_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
