# FinSight AI

**Real-time financial-intelligence platform.** Streams market, news, and SEC data through a Kafka → Spark/Delta medallion, serves point-in-time features from Feast/Redis, and reasons over them with a 6-agent LangGraph crew plus an anomaly model — exposed via FastAPI and a Streamlit dashboard.

The core analytics run on **real financial data, no paid API keys**: real market prices from Yahoo Finance and a FinBERT sentiment component evaluated against the human-labelled Financial PhraseBank. See [Real data](#real-data-yfinance--financial-phrasebank) for the exact, reproducible numbers.

Runs end-to-end **on a laptop for $0** with local Ollama. Ships with Terraform (EKS) and Helm for cloud deployment.

<p align="center">
  <img src="assets/hero.png" width="620"><br>
  <sub>FinBERT scored against real human labels (Financial PhraseBank, 4,846 sentences): 0.890 accuracy.</sub>
</p>

---

## Real data (yfinance + Financial PhraseBank)

Most of this repo is infrastructure, but the two things that actually decide whether the platform *works* — anomaly detection and sentiment — now run on genuinely real inputs, and the numbers below are reproducible in a fresh venv with no API keys:

```bash
python -m venv .venv-real && source .venv-real/bin/activate
pip install -r real_data/requirements.txt

python real_data/scripts/download_market_data.py   # real prices -> data/ (gitignored)
python real_data/run_local.py                       # anomaly detection + FinBERT eval
```

**Anomaly detection on real prices.** `real_data/features.py` pulls real daily OHLCV for a basket (AAPL, MSFT, NVDA, AMZN, JPM, XOM, TSLA, ^GSPC — ~2 years, ~480 bars each) via `yfinance`, computes real returns, rolling volatility and z-scores, and runs the same scikit-learn Isolation Forest the project uses. Fitting on real data (contamination 3%), it flags the actual volatility spikes — e.g. **2025-04-09** (the post-tariff-pause rally: S&P +9.5%, TSLA +22.7%, NVDA +18.7%) tops the list for every ticker, and **2025-01-27** surfaces NVDA's −17% DeepSeek-selloff day. These are real market events, not synthetic injections.

**Sentiment evaluated against real labels.** `real_data/sentiment_eval.py` scores the exact FinBERT model the Silver layer uses (`ProsusAI/finbert`) against the **Financial PhraseBank** (Malo et al., 2014 — ~4,800 finance sentences hand-labelled by finance experts, loaded via HuggingFace `datasets`, config `sentences_50agree`). Measured on all 4,846 sentences:

| Metric | Value |
|---|---|
| Accuracy | **0.890** |
| Macro-F1 | **0.882** |
| Weighted-F1 | **0.891** |
| Per-class F1 | negative 0.879 · neutral 0.907 · positive 0.862 |

*(FinBERT, ProsusAI/finbert, on Financial PhraseBank `sentences_50agree`, n=4,846. Reproduce with `python real_data/sentiment_eval.py`.)*

**Streaming is a replay, and it's labelled as such.** `real_data/replay.py` feeds these *real* bars through the streaming shape of the pipeline. The prices, returns and z-scores are real; the **only** synthetic element is the inter-bar timing (historical daily bars replayed on an artificial clock), and every emitted event carries `replay: True`. There is no live market connection.

Real vs synthetic, stated plainly:

| Component | Status |
|---|---|
| Market prices / returns / volatility | **Real** (Yahoo Finance via yfinance) |
| Anomaly detection inputs & flags | **Real** (Isolation Forest on real price moves) |
| Sentiment evaluation | **Real** (FinBERT vs Financial PhraseBank human labels) |
| Streaming replay *timing* | Synthetic (labelled `replay: True`) |
| Kafka/Spark/Feast bootstrap data (before a pipeline run) | Synthetic placeholder |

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

Two categories here. **Real, reproducible** numbers come from the `real_data/` path (yfinance + Financial PhraseBank, no keys) and are regenerated by `python real_data/run_local.py`. **Repo facts** are just counts. Nothing below is assumed or hand-picked.

| Item | Value | Source |
|---|---|---|
| **FinBERT accuracy (real labels)** | **0.890** | `real_data/sentiment_eval.py` — Financial PhraseBank `sentences_50agree`, n=4,846 |
| **FinBERT macro-F1 (real labels)** | **0.882** | same |
| **Anomaly detection** | Isolation Forest on real returns/volatility; flags real spikes (e.g. 2025-04-09 rally, 2025-01-27 NVDA −17%) | `real_data/features.py` |
| Market data | Real daily OHLCV, 8 tickers × ~480 bars, no API key | `real_data/scripts/download_market_data.py` |
| Avro schemas | 4 (news, market tick, SEC filing, earnings) | `ingestion/schemas/` |
| Feature store | Feast views + Redis online cache + Chroma vectors | `feature_store/` |
| Agents | 6 specialized ReAct agents under a supervisor | `ai_core/orchestration/` |
| Anomaly ensemble (infra) | XGBoost + Isolation Forest with SHAP, MLflow-tracked | `ai_core/ml/training/anomaly_trainer.py` |
| Sentiment (in pipeline) | FinBERT via PySpark UDF (3-class), severity-gated by Great Expectations | `processing/silver/news_silver.py` |
| Observability | Prometheus metrics + Grafana dashboards + Jaeger traces | `serving/` |
| Local cost | **$0** — Yahoo Finance + local FinBERT + Ollama | — |

**Honesty notes.**
- The FinBERT number (0.890 accuracy) is the real, whole-dataset result — reproduce it with `python real_data/sentiment_eval.py`.
- The XGBoost stage of `anomaly_trainer.py` needs *labelled* anomalies from a populated Gold table, which a fresh checkout does not have; the **real** anomaly result in this repo is the Isolation Forest in `real_data/features.py`, which is unsupervised and runs on real prices with no labels required. The XGBoost ensemble remains as pipeline infrastructure, not as a claimed benchmark.
- Earlier revisions of this README claimed "82 files / ~9,500 LOC / 75 unit tests" and a fixed "87% FinBERT accuracy / 0.91 AUC-ROC." Those were inflated or unverifiable and are gone. The only ML quality number now asserted is the one you can reproduce above.

---

## Repository layout

```
finsight-ai/
├── real_data/        REAL-data path (zero infra): yfinance pull, anomaly detection on
│                     real prices, FinBERT vs Financial PhraseBank eval, real-bar replay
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

The `real_data/` directory is the fastest way to see the platform do real work — it needs no Docker, no Kafka, and no keys. Everything else is the streaming/serving infrastructure that path plugs into.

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
