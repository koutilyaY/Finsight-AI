# FinSight AI

**Real-time financial-intelligence platform.** Streams market, news, and SEC data through a Kafka → Spark/Delta medallion, serves point-in-time features from Feast/Redis, and reasons over them with a 6-agent LangGraph crew plus an XGBoost anomaly model — exposed via FastAPI and a Streamlit dashboard.

Runs end-to-end **on a laptop for $0** with local Ollama. Ships with Terraform (EKS) and Helm for cloud deployment.

<p>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white">
  <img alt="Kafka + Avro" src="https://img.shields.io/badge/Kafka-Avro%20%2B%20Schema%20Registry-231F20?logo=apachekafka&logoColor=white">
  <img alt="Spark + Delta" src="https://img.shields.io/badge/Spark-Delta%20Lake-E25A1C?logo=apachespark&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-6%20agents-1C3C3C">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-serving-009688?logo=fastapi&logoColor=white">
  <img alt="Observability" src="https://img.shields.io/badge/Prometheus%20%2B%20Grafana%20%2B%20Jaeger-observability-E6522C?logo=prometheus&logoColor=white">
  <img alt="Cost" src="https://img.shields.io/badge/local%20cost-%240-success">
</p>

---

## TL;DR — quickstart

> No single root `docker-compose.yml`. Each of the five layers owns its own compose file. `./setup.sh` is the one-command path that boots every layer, bootstraps Kafka/Feast, and launches the app services. For a hand-controlled boot (and the full host **port map**), see [`RUNNING.md`](RUNNING.md).

```bash
git clone https://github.com/koutilyaY/finsight-ai.git
cd finsight-ai

# 1. Configure (free-tier API keys are optional — serving/dashboard run without them)
cp ingestion/.env.example .env      # then edit NEWSAPI_KEY, ALPHA_VANTAGE_KEY, ...

# 2. Bootstrap + launch everything (Docker infra + topics + Feast + app services)
chmod +x setup.sh
./setup.sh                 # use --skip-llm for a mock LLM (no 4.7 GB Ollama pull)
```

Then open:

| Service | URL | Credentials |
|---|---|---|
| **Dashboard** (start here) | http://localhost:8501 | — |
| API docs | http://localhost:8000/docs | — |
| Feature API docs | http://localhost:8003/docs | — |
| MLflow | http://localhost:5001 | — |
| Grafana | http://localhost:3000 | `admin` / `$GRAFANA_ADMIN_PASSWORD` (see `.env`) |
| Jaeger | http://localhost:16686 | — |
| Kafdrop | http://localhost:9005 | — |
| MinIO | http://localhost:9003 | `$MINIO_ROOT_USER` / `$MINIO_ROOT_PASSWORD` (see `.env`) |
| Prometheus | http://localhost:9090 | — |

<details>
<summary><strong>Prefer to boot layers by hand?</strong></summary>

```bash
docker compose -f ingestion/docker-compose.yml      up -d   # Kafka, Schema Registry, Kafdrop
docker compose -f feature_store/docker-compose.yml  up -d   # Redis, Chroma, Feast DB
docker compose -f ai_core/docker-compose.yml        up -d   # MLflow, Jupyter (Ollama optional)
docker compose -f processing/docker-compose.yml     up -d   # MinIO + Spark/Airflow (optional)
docker compose -f serving/docker-compose.yml         up -d   # Prometheus, Grafana, Jaeger
```

App services (Feature API `:8003`, Main API `:8000`, Streamlit `:8501`) are started separately — see [`RUNNING.md`](RUNNING.md) for the exact env vars and start order. Many host ports are remapped (Redis `6380`, MLflow `5001`, Kafka `9094`, …) to avoid local conflicts; the full table lives in `RUNNING.md`.

</details>

---

## Why this project

Financial signals arrive faster than any analyst can read them — a filing, a price spike, and a news headline that only matter *together*. FinSight AI is an end-to-end demonstration of the data + ML + LLM stack required to close that loop:

- **Streaming, not batch dumps.** Typed Avro events flow through Kafka with a Schema Registry guarding compatibility, so an upstream schema change can't silently corrupt downstream tables.
- **A real medallion.** Bronze (raw, append-only Delta) → Silver (FinBERT sentiment, OHLCV, rolling Z-scores) → Gold (dbt models) — each layer isolated so a slow transform never blocks fresh data landing.
- **Point-in-time correct features.** Feast + Redis serve the same feature definitions to training (as-of date *T*) and serving (as-of `now()`), avoiding training/serving skew.
- **Explainable AI, orchestrated.** A LangGraph supervisor routes work across six specialist agents and an XGBoost anomaly model with SHAP explanations — every tool call traced in Jaeger.
- **Portable.** Identical code runs on a laptop with Ollama (`$0`) or on EKS via the included Terraform + Helm.

---

## Architecture

```mermaid
flowchart TB
    subgraph L1["① INGESTION — Kafka + Avro"]
        SRC["NewsAPI · Alpha Vantage · SEC EDGAR · Earnings"] --> KAFKA["Kafka topics"]
        KAFKA --> SR["Schema Registry (Avro)"]
    end

    subgraph L2["② PROCESSING — Spark + Delta medallion"]
        BRONZE["Bronze (raw, append-only)"] --> SILVER["Silver (FinBERT · OHLCV · Z-score)"]
        SILVER --> GOLD["Gold (dbt models + tests)"]
    end

    subgraph L3["③ FEATURE STORE — Feast + Redis + Chroma"]
        FEAST["Feast feature views"] --> REDIS["Redis online cache"]
        CHROMA["Chroma vector store (RAG)"]
    end

    subgraph L4["④ AI CORE — LangGraph + XGBoost + MLflow"]
        SUP["Supervisor"]
        SUP --> A1["Research"] --> A2["RAG"] --> A3["SQL"]
        A3 --> A4["Sentiment"] --> A5["Anomaly (XGBoost + SHAP)"] --> A6["Report"]
    end

    subgraph L5["⑤ SERVING & OBSERVABILITY"]
        API["FastAPI (SSE streaming)"] --> UI["Streamlit dashboard"]
        OBS["Prometheus · Grafana · Jaeger"]
    end

    SR --> BRONZE
    GOLD --> FEAST
    REDIS --> SUP
    CHROMA --> A2
    A6 --> API
    SUP -.traces.-> OBS
    API -.metrics.-> OBS
```

The six agents run under a **supervisor** pattern (sequential by default, parallel-capable) because financial analysis has a natural dependency order: you can't write the report before running anomaly detection, and you can't run anomaly detection before pulling the metrics.

---

## The 6 agents

| # | Agent | Job | Tools |
|---|---|---|---|
| 1 | **Research** | Gather recent contextual signal for the symbol | web / context tools |
| 2 | **RAG** | Retrieve primary-source documents (filings, news) | Chroma search + rerank |
| 3 | **SQL** | Pull quantitative metrics from Gold tables | Spark SQL |
| 4 | **Sentiment** | Interpret FinBERT sentiment features | Redis feature retrieval |
| 5 | **Anomaly** | Run XGBoost detection, explain with SHAP | model inference + SHAP |
| 6 | **Report** | Synthesize all agent outputs into the final report | structured output |

State flows through a typed LangGraph `TypedDict`; each agent reads from and writes to shared state, and the Report agent sees the full history. Implementation: `ai_core/orchestration/langgraph_workflow.py`, tools in `ai_core/tools/agent_tools.py`.

---

## Tech stack

| Layer | Technologies |
|---|---|
| **Ingestion** | Apache Kafka, Avro, Confluent Schema Registry, Kafka Connect, Kafdrop |
| **Processing** | Apache Spark (Structured Streaming), Delta Lake, dbt, Great Expectations, Airflow, MinIO (S3) |
| **Feature store** | Feast, Redis (online), Chroma (vector / RAG), Postgres (registry) |
| **AI core** | LangGraph, FinBERT (sentiment), XGBoost + Isolation Forest, SHAP, MLflow, Ollama / OpenAI (swappable LLM) |
| **Serving** | FastAPI (async + SSE), Streamlit |
| **Observability** | Prometheus, Grafana, Jaeger (OpenTelemetry) |
| **Infra / MLOps** | Docker Compose (per layer), Terraform (EKS, S3), Helm, GitHub Actions |

---

## Metrics & scope

Numbers below are taken directly from the repository. ML quality figures are reported on **sample / holdout data**; on a fresh boot the bootstrap model trains on **synthetic** data (Gold tables are empty until the pipeline runs), so treat them as indicative rather than benchmarked-in-CI.

| Item | Value | Source |
|---|---|---|
| Source files (Python) | ~64 | repo |
| Test suites | 8 | `*/tests/` |
| Avro schemas | 4 (news, market tick, SEC filing, earnings) | `ingestion/schemas/` |
| Feature store | Feast views + Redis online cache + Chroma vectors | `feature_store/` |
| Agents | 6 specialized ReAct agents under a supervisor | `ai_core/orchestration/` |
| Anomaly model | XGBoost + Isolation Forest ensemble, SHAP explanations | `ai_core/ml/training/anomaly_trainer.py` |
| Anomaly AUC-ROC | ~0.91 *(reported on holdout in the trainer docstring; bootstrap run uses synthetic data)* | `anomaly_trainer.py` |
| Sentiment | FinBERT via PySpark UDF (3-class), severity-gated by Great Expectations | `processing/silver/news_silver.py` |
| Observability | Prometheus metrics + Grafana dashboards + Jaeger traces | `serving/` |
| Local cost | **$0** with Ollama | — |

> Earlier revisions of this README claimed "82 files / ~9,500 LOC / 75 unit tests" and a fixed "87% FinBERT accuracy." Those figures were inflated or unverifiable and have been removed: FinBERT is used but no accuracy number is asserted, and the AUC-ROC figure is explicitly labeled as sample/holdout.

---

## Repository layout

```
finsight-ai/
├── ingestion/        Kafka producers, Avro schemas, Schema Registry, DLQ  · docker-compose.yml
├── processing/       Bronze → Silver → Gold (Spark/Delta + dbt + Great Expectations)  · docker-compose.yml
├── feature_store/    Feast definitions, Redis client, Chroma vectors, feature serving API  · docker-compose.yml
├── ai_core/          LangGraph 6-agent workflow, XGBoost/IsolationForest, MLflow registry  · docker-compose.yml
├── serving/          FastAPI (SSE), Streamlit dashboard, Prometheus/Grafana/Jaeger config  · docker-compose.yml
├── mlops/            Terraform (EKS, S3), Helm chart, GitHub Actions, infra tests
├── setup.sh          One-command bootstrap + launch
├── RUNNING.md        Port map + step-by-step manual run guide
├── DECISIONS.md      Architecture decision record
└── README.md
```

Each layer is independently composable — boot only what you need.

---

## Testing

```bash
pip install -r serving/requirements.txt      # plus other layers as needed (see RUNNING.md)
pytest                                        # runs the 8 suites under */tests/
```

Tests are designed to run without external services (e.g. `fakeredis`, mock LLM), so they pass locally without Kafka or a cloud account.

---

## Observability

| Tool | Port | What you see |
|---|---|---|
| **Prometheus** | 9090 | Custom metrics: latency, cache hit rate, model health |
| **Grafana** | 3000 | Dashboards (P95 latency, cache hit, model/quality panels) — `admin` / `$GRAFANA_ADMIN_PASSWORD` (see `.env`) |
| **Jaeger** | 16686 | OpenTelemetry traces of the full agent execution graph |
| **Alertmanager** | 9093 | Alert routing (model-drift, freshness, error-rate rules) |

Every agent tool call and inference is traced end-to-end, so a slow analysis can be diagnosed span-by-span in Jaeger.

---

## Cloud deployment

`mlops/` contains the production path: **Terraform** modules for EKS and S3 (`mlops/terraform/`) and a **Helm** chart (`mlops/helm/finsight/`), wired with GitHub Actions. The application code is identical to the local stack — only configuration (LLM provider, storage backend, broker endpoints) changes.

---

## License

See repository for license terms. Built as an end-to-end reference implementation of a real-time data + ML + LLM platform.
