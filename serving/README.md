# FinSight AI — Serving & Observability Layer

Production-grade serving stack: FastAPI + Streamlit + Prometheus + Grafana + Jaeger.

## Quick start

```bash
cd serving
docker-compose up -d

pip install -r requirements.txt

# Start the API
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4

# Start the Streamlit dashboard
streamlit run dashboard/streamlit_app.py --server.port 8501

# Run the load test (after API is running)
locust -f scripts/load_test.py --host http://localhost:8000 --users 20 --spawn-rate 5 --run-time 30s --headless
```

## Service URLs

| Service | URL | Purpose |
|---|---|---|
| Streamlit | http://localhost:8501 | **Main demo dashboard** |
| FastAPI | http://localhost:8000/docs | API documentation |
| Grafana | http://localhost:3000 | Metrics dashboards (admin / $GRAFANA_ADMIN_PASSWORD, see .env) |
| Prometheus | http://localhost:9090 | Raw metrics + alert rules |
| Jaeger | http://localhost:16686 | Distributed traces |
| AlertManager | http://localhost:9093 | Alert routing config |
| Nginx | http://localhost:80 | Reverse proxy (all services) |

## API endpoints

```
GET  /health                  → Aggregated health (Redis, MLflow, vector store)
GET  /ready                   → Kubernetes readiness probe (lightweight)
POST /analyse/submit          → Submit multi-agent analysis (async)
GET  /analyse/result/{id}     → Poll for results
GET  /analyse/stream/{id}     → SSE stream of agent progress
GET  /analyse/history         → Recent analysis jobs
GET  /anomaly/{symbol}        → Quick XGBoost anomaly check
GET  /anomaly/batch/scan      → Scan full watchlist for anomalies
GET  /features/rankings       → Top/bottom N symbols by sentiment
GET  /metrics                 → Prometheus scrape endpoint
```

## Streamlit dashboard pages

| Page | What it shows |
|---|---|
| 🏠 Overview | Sentiment heatmap (treemap), bullish/bearish rankings, live anomaly alerts |
| 🔍 Deep Analysis | Single-symbol full analysis with agent reasoning traces + SHAP chart |
| 📊 Model Monitor | MLflow model versions, staging vs production comparison, score distribution |
| ⚡ Live Anomalies | Real-time anomaly scanner, expandable alerts, one-click deep analysis |

## Key design decisions

**Why async job pattern for /analyse/submit?**
Full LangGraph analysis takes 30–90 seconds (6 agents, each doing I/O).
A synchronous HTTP request would time out behind Nginx (default 60s).
The async job pattern returns in < 100ms, then SSE streams real-time progress.
Clients can disconnect and reconnect without losing results (Redis-persisted).

**Why SSE over WebSockets for progress streaming?**
Analysis is unidirectional — server sends progress, client never responds mid-stream.
SSE is simpler (standard HTTP), automatically reconnects on disconnect, works
through proxies and load balancers without special configuration. WebSockets
require stateful connections that complicate horizontal scaling.

**Why Nginx in front of FastAPI?**
- Rate limiting at the edge (before FastAPI processes the request)
- SSL termination (add TLS cert in production)
- WebSocket upgrade for Streamlit (X-Upgrade: websocket header)
- Compression (gzip on JSON responses)
- Security headers (X-Frame-Options, X-Content-Type-Options)

**Why Jaeger over just Prometheus for tracing?**
Prometheus gives you aggregate metrics (P99 latency, error rate).
Jaeger gives you individual request traces — critical for debugging why
*one specific analysis job* took 90 seconds. You can see exactly which
agent blocked, which tool call timed out, and at what timestamp.

**What the load test revealed in development:**
- Redis connection pool default (10 connections) was too small for 50 concurrent users
- Bumping to max_connections=50 dropped P99 from 850ms to 85ms on /anomaly
- The Isolation Forest model reload on every cache miss added 400ms — solved by the in-process singleton cache in anomaly_inference.py

## Running tests

```bash
pytest tests/test_serving.py -v    # 20 tests, ~5s, no external services needed
```

## File structure

```
serving/
├── api/
│   ├── main.py                       ← FastAPI app: CORS, OTel, Prometheus, rate limit
│   ├── routers/
│   │   ├── analysis.py               ← Submit, poll, SSE stream, history
│   │   └── health.py                 ← /health, /ready, /anomaly, /features
│   └── middleware/
│       └── logging_middleware.py     ← Structured JSON logging + rate limiting
├── dashboard/
│   └── streamlit_app.py             ← 4-page interactive demo dashboard
├── prometheus/
│   ├── prometheus.yml               ← Scrape configs for all FinSight services
│   └── alerts.yml                   ← 14 alerting rules (critical/warning/info)
├── grafana/
│   ├── dashboards/overview.json     ← Pre-built API + ML metrics dashboard
│   └── provisioning/                ← Auto-load datasources and dashboards
├── alertmanager/alertmanager.yml   ← Slack routing by severity
├── nginx/nginx.conf                 ← Reverse proxy, rate limiting, security headers
├── scripts/load_test.py            ← Locust load test (50 users, realistic mix)
└── tests/test_serving.py           ← 20 unit tests (mocked, no services needed)
```
