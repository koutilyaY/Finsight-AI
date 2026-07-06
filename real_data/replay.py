"""
real_data/replay.py

Replay REAL cached market bars through the streaming shape of the pipeline.

What is real:  every price, volume, return and z-score below comes from the
               Yahoo Finance cache.
What is synthetic:  ONLY the timing. Historical daily bars did not arrive one
               per `--speed` seconds — we replay them on an artificial clock so
               the streaming/agent layer has a live-looking feed to consume.
               This is a replay, not a live market connection, and it is
               labelled as such in the emitted events (`replay: True`).

The events emitted here match the fields the existing MarketTick producer would
put on Kafka (symbol, price, volume, change_pct, timestamp), so the same
downstream code path can consume real data. When Kafka is available and
confluent_kafka is installed, `--to-kafka` publishes to raw.market_ticks;
otherwise it prints events to stdout (the zero-infra path).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from real_data.features import load_prices, compute_features  # noqa: E402


def build_events(ticker: str, limit: int | None = None) -> list[dict]:
    """
    Turn a ticker's real bars into replay events, newest last.

    Each event carries the real close/volume/return plus the rolling z-score,
    and is explicitly flagged replay=True with the real bar date preserved.
    """
    prices = load_prices(ticker)
    feats = compute_features(prices)
    # Align features back onto price rows (features drop the warm-up window).
    joined = prices.join(feats[["return_pct", "return_zscore", "abs_return_pct"]],
                         how="inner")

    events = []
    for idx, row in joined.iterrows():
        events.append({
            "event_id": str(uuid4()),
            "symbol": ticker,
            "price": round(float(row["Close"]), 4),
            "volume": int(row["Volume"]) if "Volume" in joined.columns
                       and row["Volume"] == row["Volume"] else 0,
            "change_pct": round(float(row["return_pct"]), 4),
            "return_zscore": round(float(row["return_zscore"]), 4),
            "bar_date": str(idx.date()) if hasattr(idx, "date") else str(idx),
            # Honesty flags: the data is real, the arrival time is not.
            "replay": True,
            "real_data_source": "Yahoo Finance (yfinance)",
            "replayed_at": datetime.now(timezone.utc).isoformat(),
        })
    if limit is not None:
        events = events[-limit:]
    return events


def to_kafka(events: list[dict], topic: str = "raw.market_ticks") -> int:
    """Publish replay events to Kafka if the infra is available."""
    from confluent_kafka import Producer

    bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9094")
    producer = Producer({"bootstrap.servers": bootstrap})
    sent = 0
    for ev in events:
        producer.produce(topic, key=ev["symbol"], value=json.dumps(ev).encode())
        sent += 1
    producer.flush()
    return sent


def stream_stdout(events: list[dict], speed: float) -> None:
    """Zero-infra replay: print events on the artificial clock."""
    for ev in events:
        # Highlight the notable real moves so the replay is legible.
        flag = "  <-- large real move" if abs(ev["return_zscore"]) >= 2.5 else ""
        print(f"[replay] {ev['bar_date']} {ev['symbol']:>6} "
              f"px={ev['price']:>10.2f} ret={ev['change_pct']:>6.2f}% "
              f"z={ev['return_zscore']:>5.2f}{flag}")
        if speed > 0:
            time.sleep(speed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="AAPL", help="Ticker to replay.")
    parser.add_argument("--limit", type=int, default=30,
                        help="Replay only the last N bars (default 30).")
    parser.add_argument("--speed", type=float, default=0.05,
                        help="Seconds between replayed bars (artificial clock). 0 = as fast as possible.")
    parser.add_argument("--to-kafka", action="store_true",
                        help="Publish to Kafka (raw.market_ticks) instead of stdout.")
    args = parser.parse_args()

    print(f"Replaying REAL {args.ticker} bars "
          f"(timing is synthetic, prices are real from Yahoo Finance)\n")
    events = build_events(args.ticker, args.limit)

    if args.to_kafka:
        try:
            sent = to_kafka(events)
            print(f"Published {sent} real bars to Kafka topic raw.market_ticks")
        except Exception as exc:
            print(f"Kafka unavailable ({exc}); falling back to stdout.\n")
            stream_stdout(events, args.speed)
    else:
        stream_stdout(events, args.speed)

    print(f"\nReplayed {len(events)} real bars. "
          f"(Prices/returns real; inter-bar timing synthetic.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
