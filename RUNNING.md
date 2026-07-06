# FinsightAI — Running from Scratch

Complete guide to start the full FinsightAI stack on a fresh machine or after a reboot.

---

## Fastest path: real-data analysis, no Docker

If you just want to see the platform run on real data — real prices, real sentiment
evaluation — you do **not** need Docker, Kafka, or any API key:

```bash
python -m venv .venv-real && source .venv-real/bin/activate
pip install -r real_data/requirements.txt

python real_data/scripts/download_market_data.py   # real OHLCV -> data/ (gitignored)
python real_data/run_local.py                       # anomaly detection + FinBERT eval

# extras
python real_data/run_local.py --skip-sentiment      # anomaly only (seconds)
python real_data/replay.py --ticker NVDA            # replay real bars (synthetic timing)
pytest real_data/tests/                             # offline plumbing tests
```

`run_local.py` prints what the Isolation Forest flagged on real price moves and
FinBERT's real accuracy / macro-F1 against the Financial PhraseBank. The rest of
this guide is the full streaming stack that this path plugs into.

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Docker Desktop | 4.x+ | Must be running before any step |
| Python | 3.11+ | Use pyenv or system Python |
| pip | latest | `pip install --upgrade pip` |

---

## Port Map

All ports below are **host** ports. Several were remapped from the original defaults to avoid conflicts with other running services (e.g. a retailpulse stack).

| Service | Host Port | Notes |
|---------|-----------|-------|
| Main API | 8000 | FastAPI serving |
| Feature Serving API | 8003 | Redis + Chroma feature retrieval |
| Streamlit Dashboard | 8501 | Primary demo UI |
| MLflow | 5001 | Remapped (5000 = macOS AirPlay) |
| Grafana | 3000 | admin / $GRAFANA_ADMIN_PASSWORD (see .env) |
| Jaeger UI | 16686 | Distributed tracing |
| Kafdrop | 9005 | Kafka browser (9000 in use) |
| MinIO Web UI | 9003 | $MINIO_ROOT_USER / $MINIO_ROOT_PASSWORD (see .env) (9001 in use) |
| MinIO S3 API | 9002 | Internal use |
| Kafka | 9094 | Host access (9092 in use) |
| Schema Registry | 8081 | |
| Kafka Connect | 8083 | |
| Redis | 6380 | Host access (6379 in use) |
| Chroma | 8002 | Vector DB |
| Feast feature server | 6566 | Internal container |
| feast-db (Postgres) | 5434 | Host access (5433 in use) |
| Redis Insight | 8001 | GUI for Redis |
| Prometheus | 9090 | Metrics |
| Alertmanager | 9093 | Alert routing |
| Jupyter | 8888 | Notebooks |
| Ollama | 11434 | Local LLM |
| Spark Master UI | 8080 | |
| Airflow UI | 8090 | admin / admin |

---

## Step 1 — Clone and Enter the Project

```bash
cd /Users/koutilyayenumula/FinsightAI
```

---

## Step 2 — Create the `.env` File

```bash
cp ingestion/.env.example .env
```

Edit `.env` and set your keys:

```env
NEWSAPI_KEY=<your_key>           # https://newsapi.org/register (free)
ALPHA_VANTAGE_KEY=<your_key>     # https://alphavantage.co (free)
SEC_USER_AGENT=YourName your@email.com
KAFKA_BOOTSTRAP_SERVERS=localhost:9094
SCHEMA_REGISTRY_URL=http://localhost:8081
```

> The `NEWSAPI_KEY` and `ALPHA_VANTAGE_KEY` are only needed for the ingestion producers.
> The serving API and dashboard work without them.

---

## Step 3 — Install Python Dependencies

Run from the project root:

```bash
# Install feast first so its redis dependency resolves correctly
pip install feast==0.39.0 "feast[redis]" "feast[spark]" "feast[postgres]"

# Install serving layer
pip install -r serving/requirements.txt

# Install remaining feature_store packages
pip install chromadb==0.5.0 sentence-transformers==2.7.0 fakeredis==2.23.2 \
    prometheus-fastapi-instrumentator==6.1.0 python-json-logger==2.0.7

# Install OTLP exporter (replaces deprecated Jaeger exporter)
pip install opentelemetry-exporter-otlp-proto-http
```

---

## Step 4 — Start Docker Infrastructure

Run each command from the project root. Order matters — ingestion (Kafka) must start before feature_store (which references kafka internally).

```bash
# 1. Ingestion layer — Kafka, Zookeeper, Schema Registry, Kafka Connect, Kafdrop
docker compose -f ingestion/docker-compose.yml up -d

# 2. Feature & Vector Store — Redis, Chroma, Feast DB
docker compose -f feature_store/docker-compose.yml up -d redis chroma feast-registry-db redis-exporter

# 3. AI/ML Core — MLflow, Jupyter (skip Ollama for faster startup)
docker compose -f ai_core/docker-compose.yml up -d mlflow-db mlflow jupyter

# 4. Processing — MinIO (Delta Lake storage) only; Spark/Airflow are optional
docker compose -f processing/docker-compose.yml up -d minio minio-setup

# 5. Serving observability — Prometheus, Grafana, Jaeger, Alertmanager
docker compose -f serving/docker-compose.yml up -d prometheus grafana jaeger alertmanager
```

### Verify Docker containers are healthy

```bash
docker ps --filter "name=finsight" --format "table {{.Names}}\t{{.Status}}" | sort
```

Expected healthy containers before proceeding:

```
finsight-chroma          Up ... (healthy)
finsight-feast-db        Up ... (healthy)
finsight-grafana         Up ... (healthy)
finsight-jaeger          Up ...
finsight-kafka           Up ... (healthy)
finsight-minio           Up ... (healthy)
finsight-mlflow          Up ... (health: starting → healthy after ~30s)
finsight-mlflow-db       Up ... (healthy)
finsight-prometheus      Up ... (healthy)
finsight-redis           Up ... (healthy)
finsight-schema-registry Up ... (healthy)
finsight-zookeeper       Up ... (healthy)
```

> **MLflow** takes ~30 seconds on first start (installs psycopg2-binary, then runs DB migrations).
> **Ollama** is always `unhealthy` unless a GPU is available — this is non-blocking.

---

## Step 5 — Start Python Application Services

Open **three separate terminals** (or use `&` to background):

### Terminal 1 — Feature Serving API (port 8003)

```bash
cd /Users/koutilyayenumula/FinsightAI

REDIS_URL=redis://localhost:6380 \
MLFLOW_TRACKING_URI=http://localhost:5001 \
FEATURE_API_URL=http://localhost:8003 \
uvicorn feature_store.registry.feature_serving_api:app \
    --host 0.0.0.0 --port 8003 --log-level warning
```

### Terminal 2 — Main Serving API (port 8000)

```bash
cd /Users/koutilyayenumula/FinsightAI

REDIS_URL=redis://localhost:6380 \
MLFLOW_TRACKING_URI=http://localhost:5001 \
FEATURE_API_URL=http://localhost:8003 \
JAEGER_ENDPOINT=http://localhost:4318/v1/traces \
uvicorn serving.api.main:app \
    --host 0.0.0.0 --port 8000 --log-level warning
```

### Terminal 3 — Streamlit Dashboard (port 8501)

```bash
cd /Users/koutilyayenumula/FinsightAI

REDIS_URL=redis://localhost:6380 \
MLFLOW_TRACKING_URI=http://localhost:5001 \
FEATURE_API_URL=http://localhost:8003 \
API_BASE_URL=http://localhost:8000 \
streamlit run serving/dashboard/streamlit_app.py \
    --server.port 8501 \
    --server.headless true \
    --theme.primaryColor "#6366f1" \
    --theme.backgroundColor "#0f172a" \
    --theme.secondaryBackgroundColor "#1e293b" \
    --theme.textColor "#f8fafc" \
    --logger.level error
```

---

## Step 6 — Verify Everything is Running

```bash
# Main API health (should show all 4 checks as healthy)
curl -s http://localhost:8000/health | python3 -m json.tool

# Feature API health
curl -s http://localhost:8003/health | python3 -m json.tool
```

Expected main API response:

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "checks": {
    "redis":        { "healthy": true },
    "vector_store": { "healthy": true },
    "mlflow":       { "healthy": true },
    "feature_api":  { "healthy": true }
  }
}
```

---

## Service URLs

| UI | URL | Credentials |
|----|-----|-------------|
| **Dashboard** (start here) | http://localhost:8501 | — |
| **API Docs** | http://localhost:8000/docs | — |
| **Feature API Docs** | http://localhost:8003/docs | — |
| **MLflow** | http://localhost:5001 | — |
| **Grafana** | http://localhost:3000 | admin / $GRAFANA_ADMIN_PASSWORD (see .env) |
| **Jaeger** | http://localhost:16686 | — |
| **Kafdrop** | http://localhost:9005 | — |
| **MinIO** | http://localhost:9003 | $MINIO_ROOT_USER / $MINIO_ROOT_PASSWORD (see .env) |
| **Prometheus** | http://localhost:9090 | — |
| **Jupyter** | http://localhost:8888 | no password |

---

## Stopping Everything

```bash
# Stop Python services (Ctrl+C in each terminal, or kill by PID)
kill $(lsof -ti :8000 :8003 :8501)

# Stop Docker containers (keeps volumes — data persists)
docker compose -f serving/docker-compose.yml down
docker compose -f ai_core/docker-compose.yml down
docker compose -f feature_store/docker-compose.yml down
docker compose -f processing/docker-compose.yml down
docker compose -f ingestion/docker-compose.yml down

# Nuclear option — stop containers AND delete all data volumes
docker compose -f serving/docker-compose.yml down -v
docker compose -f ai_core/docker-compose.yml down -v
docker compose -f feature_store/docker-compose.yml down -v
docker compose -f processing/docker-compose.yml down -v
docker compose -f ingestion/docker-compose.yml down -v
```

---

## Troubleshooting

### Port already in use

```bash
# Find what's on a port
lsof -i :<port> | grep LISTEN

# Kill it
kill $(lsof -ti :<port>)
```

### Container keeps restarting

```bash
docker logs finsight-<name> --tail 30
```

### MLflow not reachable (http://localhost:5001)

MLflow takes ~30s on first boot to install dependencies and run DB migrations. If it stays unreachable:

```bash
docker logs finsight-mlflow --tail 20
# Should end with: [INFO] Booting worker with pid: ...
# And: Listening at: http://0.0.0.0:5000
```

If it shows `127.0.0.1:5000`, the `GUNICORN_CMD_ARGS` env var is not being picked up. Restart the container:

```bash
docker restart finsight-mlflow
```

### Kafka unhealthy

Kafka health check uses the internal PLAINTEXT listener on port 29092. If unhealthy:

```bash
docker logs finsight-kafka --tail 20
# Should show: [KafkaServer id=1] started

# Test manually
docker exec finsight-kafka kafka-topics --bootstrap-server localhost:29092 --list
```

### Feature API startup fails with `ModuleNotFoundError`

Make sure you are running from the **project root** (`/Users/koutilyayenumula/FinsightAI`), not from a subdirectory.

### Redis connection refused

finsight-redis is on host port **6380** (not 6379 — that's reserved for retailpulse). Always use `REDIS_URL=redis://localhost:6380`.

---

## Optional: Run Spark + Airflow (Processing Layer)

Spark and Airflow are only needed for batch pipeline jobs, not for the serving API demo.

```bash
docker compose -f processing/docker-compose.yml up -d
```

- Spark Master UI: http://localhost:8080
- Airflow UI: http://localhost:8090 (admin / admin)

> First run takes several minutes to pull images and initialize the Airflow DB.

---

## Optional: Start Ollama (Local LLM)

```bash
docker compose -f ai_core/docker-compose.yml up -d ollama
```

This pulls the `llama3.1:8b` model (~4.7 GB). The container will show as `unhealthy` while downloading. Once done, LLM calls route to `http://localhost:11434` instead of the mock.

Alternatively, set `LLM_PROVIDER=openai` and add `OPENAI_API_KEY=<key>` to `.env` to use OpenAI instead.
