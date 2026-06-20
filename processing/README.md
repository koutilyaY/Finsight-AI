# FinSight AI — Stream Processing Layer

Bronze → Silver → Gold medallion architecture on Apache Spark + Delta Lake.
Orchestrated by Apache Airflow. Gold layer transforms managed by dbt.

## Architecture

```
Kafka (raw.*) ──▶ Bronze Delta ──▶ Silver Delta ──▶ Gold Delta (dbt)
                  (append-only)    (MERGE dedup     (business aggregates
                   raw Avro)        + FinBERT)        for AI agents)

Each layer validated by Great Expectations after write.
Airflow DAG runs every 5 minutes during market hours.
```

## Data flow

| Layer | Job | Transform | Latency |
|---|---|---|---|
| Bronze | `bronze/kafka_to_bronze.py` | None — raw bytes | ~30s from Kafka |
| Silver News | `silver/news_silver.py` | Avro decode, dedup, FinBERT sentiment | ~5 min |
| Silver Market | `silver/market_silver.py` | Avro decode, Z-score, VWAP, OHLCV | ~5 min |
| Gold | `dbt run` | Joins Silver + sentiment-price divergence | ~6 min |
| Validation | `quality/ge_suites.py` | 10+ expectations per table | ~1 min |

## Quick start

```bash
cd processing

# Start the stack (add to ingestion docker-compose or run separately)
docker-compose up -d

# Wait for services, then run the Bronze job for one topic
python bronze/kafka_to_bronze.py --topic raw.news

# In a second terminal: run Silver
python silver/news_silver.py --watermark-hours 24

# Run dbt Gold transforms
cd gold/dbt_project
dbt run --models gold_symbol_sentiment gold_anomaly_signals
dbt test

# Run maintenance (OPTIMIZE + ZORDER + VACUUM)
python scripts/delta_maintenance.py
```

**Airflow UI:** http://localhost:8090 (admin/admin)
**Spark UI:** http://localhost:8080
**MinIO UI:** http://localhost:9001 ($MINIO_ROOT_USER / $MINIO_ROOT_PASSWORD, see .env)

## Key design decisions

**Why append-only Bronze?**
Bronze is the immutable audit log. If Silver has a bug, reprocess from Bronze without touching Kafka. This is only possible if Bronze is never modified.

**Why MERGE in Silver instead of overwrite?**
Overwrite would re-score FinBERT sentiment on every record on every run — expensive and slow. MERGE upserts only new records and updates sentiment for re-processed articles.

**Why dbt for Gold instead of PySpark?**
SQL is readable by analysts. dbt tests are declarative (`unique`, `not_null`, `accepted_values`). dbt docs generate a free lineage graph. Business logic in dbt is independently testable and version-controlled separate from the Spark jobs.

**Why ZORDER BY (symbol, published_at)?**
AI agents query by symbol first, then time range. ZORDER co-locates data on disk so Spark skips entire files during predicate pushdown — 10-20× faster than a full table scan on unordered Parquet.

**Why FinBERT over VADER or TextBlob?**
FinBERT is fine-tuned on financial text (SEC filings, earnings calls, financial news). VADER was designed for social media. TextBlob is general-purpose. FinBERT achieves ~87% accuracy on financial sentiment vs ~65% for VADER on our test set.

## Running tests

```bash
pytest tests/test_silver_market.py -v      # Unit tests: 15 tests, ~30s
pytest tests/ -v                           # All tests
```

## File structure

```
processing/
├── bronze/
│   └── kafka_to_bronze.py          ← Streaming: Kafka → Bronze Delta
├── silver/
│   ├── news_silver.py              ← Batch: Bronze → Silver (FinBERT)
│   └── market_silver.py            ← Batch: Bronze → Silver (Z-score, OHLCV)
├── gold/
│   └── dbt_project/
│       ├── models/marts/
│       │   ├── gold_symbol_sentiment.sql   ← Sentiment + price join
│       │   └── gold_anomaly_signals.sql    ← ML feature table
│       └── models/schema.yml              ← Sources + column tests
├── quality/
│   └── ge_suites.py                ← Great Expectations suites + runner
├── orchestration/
│   └── dags/
│       └── finsight_medallion_dag.py  ← Airflow DAG (full pipeline)
├── scripts/
│   └── delta_maintenance.py        ← OPTIMIZE + ZORDER + VACUUM
├── config/
│   └── spark_session.py            ← Shared SparkSession builder
├── tests/
│   └── test_silver_market.py       ← 15 unit tests (local Spark)
└── docker-compose.yml              ← Spark + MinIO + Airflow
```
