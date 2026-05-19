# FinSight AI — Ingestion Layer

Real-time financial data ingestion via Apache Kafka. Produces ~1M events/day
from four source types into a medallion-ready Bronze landing zone.

## Architecture

```
NewsAPI ──────────┐
Alpha Vantage ────┼──▶  Producers (Python)  ──▶  Kafka Topics  ──▶  PySpark (Silver layer)
SEC EDGAR ────────┤         + Avro + SR             (raw.*)
Earnings Audio ───┘       + DLQ + Metrics
```

## Topics

| Topic | Partitions | Retention | Volume |
|---|---|---|---|
| `raw.news` | 12 | 7 days | ~50K/hr |
| `raw.market_ticks` | 24 | 3 days | ~100K/min (market hours) |
| `raw.sec_filings` | 4 | 30 days | ~200/day |
| `raw.earnings_transcripts` | 4 | 90 days | ~20/quarter |

Each topic has a corresponding `.dlq` topic for failed messages.

## Producers

| Producer | Source | Interval | Key design decisions |
|---|---|---|---|
| `NewsProducer` | NewsAPI | 5 min | URL-hash dedup, ticker extraction, in-memory seen-set (→ Redis in prod) |
| `SecFilingProducer` | SEC EDGAR | 1 hr | Accession-number dedup, 1-year lookback on first run, polite 5 req/s pacing |
| `MarketTickProducer` | Alpha Vantage | 60 sec | Keyed by symbol for partition locality, market-hours gate |
| `EarningsTranscriptProducer` | Audio/Text | Daily | Whisper transcription, lazy model load, text fallback |

## Quick start

```bash
# 1. Start the stack
cd ingestion
docker-compose up -d

# 2. Wait ~30s for Kafka + Schema Registry to be healthy, then:
bash scripts/create_topics.sh
python scripts/register_schemas.py

# 3. Set API keys
export NEWSAPI_KEY=your_key
export ALPHA_VANTAGE_KEY=your_key
export KAFKA_BOOTSTRAP_SERVERS=localhost:9092
export SCHEMA_REGISTRY_URL=http://localhost:8081

# 4. Install dependencies
pip install -r requirements.txt

# 5. Run the service
python main.py
```

**Kafdrop UI** (inspect topics, messages, consumer groups):
http://localhost:9000

**Prometheus metrics**:
http://localhost:8000/metrics

## Key metrics exposed

| Metric | Type | Labels |
|---|---|---|
| `finsight_messages_produced_total` | Counter | `topic`, `status` (success\|dlq) |
| `finsight_produce_latency_seconds` | Histogram | `topic` |
| `finsight_dlq_messages_total` | Counter | `source_topic` |
| `finsight_fetch_errors_total` | Counter | `producer`, `error_type` |
| `finsight_producer_queue_messages` | Gauge | `topic` |

## Running tests

```bash
pytest tests/ -v                          # Unit tests only (fast)
pytest tests/ -v -m integration           # Includes Docker-based integration tests
```

## Production upgrade path

| Component | Dev | Production |
|---|---|---|
| Dedup store | In-memory set | Redis SETEX (24h TTL) |
| Kafka brokers | 1 (Docker) | 3+ (MSK or Confluent Cloud) |
| Replication factor | 1 | 3 |
| Secret management | env vars | AWS Secrets Manager |
| Market data | Alpha Vantage (poll) | Polygon.io WebSocket (streaming) |
| Transcript API | Whisper + Seeking Alpha | Refinitiv / Financial Modeling Prep |
| Deployment | Local | EKS (one pod per producer) |
| Schema evolution | Manual | Automated via CI/CD pipeline |

## Design decisions (DECISIONS.md excerpt)

**Why Kafka over AWS Kinesis?**
Kafka gives us Schema Registry (Avro contract enforcement), richer consumer group
semantics, and is the industry standard for data engineers. Kinesis would be
simpler to operate on AWS but would tie us to one cloud and lacks schema enforcement.

**Why Avro over JSON?**
Schema Registry enforces backward/forward compatibility — a producer can't break
a consumer silently. JSON is schema-less and doubles message size due to field
repetition. Avro reduces topic storage by ~60% for our workload.

**Why FULL_TRANSITIVE compatibility?**
BACKWARD compatibility allows new consumers to read old data, but not vice versa.
FULL_TRANSITIVE guarantees both directions — critical for reprocessing historical
Bronze data with newer schema versions during Silver-layer reruns.

**Why dedup in the producer rather than the consumer?**
Idempotent dedup at source reduces Kafka storage by ~15% on NewsAPI (many
aggregators republish identical articles). Consumer-side dedup is still needed
(in Great Expectations Silver checks) as a second line of defence.
