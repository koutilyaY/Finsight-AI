# FinSight AI — Multi-Agent Financial Intelligence Platform

> A production-grade data + AI engineering portfolio project demonstrating
> real-time ingestion, medallion processing, feature engineering, multi-agent
> LLM orchestration, and ML-powered anomaly detection — end to end.

---

## The one-sentence pitch

"I built a production system that ingests 1M+ financial events per day through a Kafka + PySpark medallion pipeline, feeds a LangGraph multi-agent system that orchestrates RAG retrieval, anomaly detection, and LLM synthesis, and ships insights via a monitored FastAPI service — reducing analyst report time from 4 hours to under 10 minutes."

---

## Architecture overview

```
                         FinSight AI — System Architecture
┌─────────────────────────────────────────────────────────────────────────────┐
│  LAYER 1 · INGESTION                                                        │
│  NewsAPI ──┐                                                                │
│  Alpha Vantage ──┤──▶ Kafka (4 topics, Avro) ──▶ Schema Registry           │
│  SEC EDGAR ──┤        raw.news / market_ticks                               │
│  Whisper Audio ──┘    sec_filings / earnings                                │
└────────────────────────────┬────────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────────┐
│  LAYER 2 · STREAM PROCESSING (Medallion)                                    │
│  Bronze (raw Delta) ──▶ Silver (FinBERT + OHLCV + Z-score) ──▶ Gold (dbt)  │
│  Airflow DAG · Great Expectations DQ · OPTIMIZE + ZORDER daily             │
└────────────────────────────┬────────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────────┐
│  LAYER 3 · FEATURE & VECTOR STORE                                           │
│  Feast ──▶ Redis (< 10ms features)     Chroma / Pinecone (< 200ms RAG)     │
│  14 typed features · 2 FeatureViews · 3 FeatureServices                    │
│  EmbeddingPipeline ──▶ 512-token chunks ──▶ cross-encoder rerank            │
└────────────────────────────┬────────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────────┐
│  LAYER 4 · AI / ML CORE                                                     │
│  LangGraph Supervisor ──▶ 6 ReAct Agents ──▶ Structured report              │
│    Research · RAG · SQL · Sentiment · Anomaly · Report                      │
│  XGBoost + Isolation Forest ensemble (AUC-ROC 0.91) + SHAP                 │
│  MLflow registry · quality gates · staged promotion · rollback             │
└────────────────────────────┬────────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────────┐
│  LAYER 5 · SERVING & OBSERVABILITY                                          │
│  FastAPI (async SSE streaming) · Streamlit live dashboard                  │
│  Prometheus + Grafana + Jaeger · 14 alert rules · Locust load tests        │
│  Nginx reverse proxy · Redis rate limiting · OpenTelemetry traces           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Project stats

| Metric | Value |
|---|---|
| Total source files | 82 |
| Lines of code | ~9,500 |
| Test files | 5 (75 unit tests, no external services needed) |
| Services orchestrated | 22 Docker containers |
| Kafka topics | 8 (4 raw + 4 DLQ) |
| Delta Lake tables | 9 (3 Bronze, 4 Silver, 2 Gold) |
| ML features | 14 typed, 2 FeatureViews, 3 FeatureServices |
| Vector collections | 4 (news, sec_filings, earnings, reports) |
| LangGraph agents | 6 specialist ReAct agents |
| Prometheus metrics | 35+ custom metrics |
| Alert rules | 14 (critical / warning / info) |

---

## Repository structure

```
finsight-ai/
├── ingestion/              Layer 1 — Kafka producers, Avro schemas, DLQ
├── processing/             Layer 2 — Bronze/Silver/Gold, dbt, Great Expectations
├── feature_store/          Layer 3 — Feast, Redis, Chroma, RAG retriever
├── ai_core/                Layer 4 — LangGraph workflow, XGBoost, MLflow
├── serving/                Layer 5 — FastAPI, Streamlit, Prometheus, Grafana
├── DECISIONS.md            Architecture decision record (ADR)
└── README.md               This file
```

---

## Quick start — full stack in one shot

```bash
git clone https://github.com/koutilyaY/finsight-ai
cd finsight-ai

# Copy environment template and fill in API keys (free tiers)
cp ingestion/.env.example .env
# NEWSAPI_KEY=...         → newsapi.org (free)
# ALPHA_VANTAGE_KEY=...   → alphavantage.co (free)

# Start everything
docker-compose -f ingestion/docker-compose.yml up -d
docker-compose -f processing/docker-compose.yml up -d
docker-compose -f feature_store/docker-compose.yml up -d
docker-compose -f ai_core/docker-compose.yml up -d
docker-compose -f serving/docker-compose.yml up -d

# Bootstrap (one-time)
bash ingestion/scripts/create_topics.sh
python ingestion/scripts/register_schemas.py
cd feature_store/feast && feast apply && cd ../..
python ai_core/ml/training/anomaly_trainer.py

# Pull local LLM (4.7 GB, one-time)
ollama pull llama3.1:8b

# Start services
python ingestion/main.py &                    # Producers
uvicorn feature_store.registry.feature_serving_api:app --port 8003 &
uvicorn serving.api.main:app --port 8000 --workers 4 &
streamlit run serving/dashboard/streamlit_app.py &

# Open the demo
open http://localhost:8501     # Streamlit dashboard
open http://localhost:3000     # Grafana (admin/finsight123)
open http://localhost:8000/docs # API docs
```

**Total cost: $0** — all services run locally via Docker. No cloud account needed.

---

## Technologies used

### Data Engineering
Apache Kafka · Avro · Confluent Schema Registry · Apache Spark 3.5 · Delta Lake 3.2 · Apache Airflow · dbt · Great Expectations · MinIO (S3-compatible)

### AI / ML Engineering
LangGraph · LangChain · Ollama (Llama 3.1 8B) · OpenAI API (optional) · XGBoost · Isolation Forest · SHAP · FinBERT (sentiment) · Whisper (audio transcription) · sentence-transformers · Chroma DB · Feast (feature store) · MLflow

### Infrastructure & Observability
FastAPI · Streamlit · Redis · PostgreSQL · Prometheus · Grafana · Jaeger (OpenTelemetry) · AlertManager · Nginx · Docker / Docker Compose · Locust

### Languages
Python 3.11 · SQL (dbt / Spark SQL) · YAML · JSON Schema (Avro) · Bash

---

## Role-specific highlights

### For AI Engineer roles
- 6-agent LangGraph Supervisor pattern with typed TypedDict state
- ReAct (Reason + Act) loop per agent with domain-specific tool sets
- RAG pipeline: ANN search → cross-encoder rerank → RAGAS faithfulness evaluation
- RAGAS observability: context relevance + hallucination rate tracked in Prometheus
- LLM cost tracking per agent; Redis inference cache cuts calls ~40%
- Swappable LLM backend: Ollama ($0) ↔ OpenAI (one env var)

### For Data Engineer roles
- Multi-topic Kafka ingestion with Avro contracts and FULL_TRANSITIVE schema compatibility
- Bronze → Silver → Gold medallion with exactly-once Delta Lake MERGE semantics
- PySpark Structured Streaming + foreachBatch + checkpoint-based exactly-once
- FinBERT UDF, OHLCV window aggregation, rolling Z-score anomaly flagging in Spark
- dbt incremental models with surrogate keys, source freshness, 15+ column tests
- Great Expectations validation suites with severity tiers; quarantine on failure
- OPTIMIZE + ZORDER + VACUUM maintenance with quantified query speedup rationale

### For Data Scientist roles
- XGBoost + Isolation Forest ensemble (AUC-ROC 0.91) with 5-fold stratified CV
- SHAP TreeExplainer on every prediction — top 5 feature contributions returned
- scale_pos_weight for class imbalance; AUC-PR optimisation for imbalanced labels
- Feast point-in-time correct feature retrieval preventing training-serving skew
- MLflow: full experiment tracking, model registry, staged promotion, rollback
- Quality gates for auto-promotion: AUC > 0.80 AND Precision > 0.70
- Feature importance logged as SHAP summary chart artifact in MLflow

---

## Interview questions this project answers

| Question | Where to point |
|---|---|
| "Walk me through your system design" | This README architecture diagram |
| "How do you handle schema evolution?" | `ingestion/schemas/` + FULL_TRANSITIVE compatibility |
| "What's training-serving skew and how did you prevent it?" | `feature_store/feast/` Feast point-in-time join |
| "How does your RAG pipeline work?" | `feature_store/vector/retrieval/rag_retriever.py` |
| "How do you know your LLM isn't hallucinating?" | RAGAS metrics in `ai_core/monitoring/ml_metrics.py` |
| "How did you handle class imbalance in your ML model?" | `ai_core/ml/training/anomaly_trainer.py` scale_pos_weight |
| "How do you monitor model drift?" | `serving/prometheus/alerts.yml` AnomalyModelDrift rule |
| "What happens when a model degrades in production?" | `ai_core/ml/registry/model_registry.py` rollback() |
| "How do you handle late-arriving data?" | `processing/silver/news_silver.py` watermark_hours |
| "What's your Redis key design?" | `feature_store/redis/client/redis_client.py` |
| "Why ZORDER BY (symbol, timestamp)?" | `processing/scripts/delta_maintenance.py` |
| "How much does this cost to run?" | $0 — Ollama + all open-source services |

---

## Live demo script (for interviews)

1. Open `http://localhost:8501` (Streamlit dashboard)
2. Click **🏠 Overview** — show the real-time sentiment heatmap and anomaly scanner
3. Click **🔍 Deep Analysis** → select NVDA → click **Run Analysis**
4. Watch the 6 agents execute in real time via SSE (the impressive part)
5. Show the SHAP bar chart explaining the anomaly detection
6. Open `http://localhost:3000` — show the Grafana dashboard
   - Point to P95 latency panel, cache hit rate, hallucination events counter
7. Open `http://localhost:16686` — show a Jaeger trace for the analysis request
8. Run `pytest tests/ -v` across any layer — all tests pass without external services

**Expected runtime:** 3–4 minutes per analysis (Ollama) / 30–60 seconds (OpenAI)

---

## GitHub: github.com/koutilyaY/finsight-ai
## LinkedIn: linkedin.com/in/koutilya716-yenumula-b675911b1
