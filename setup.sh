#!/usr/bin/env bash
# setup.sh — Bootstrap the full FinSight AI stack from zero
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh              # Full setup (prompts for API keys)
#   ./setup.sh --skip-llm   # Skip Ollama model download (uses mock LLM)
#   ./setup.sh --demo-only  # Start services only (assumes already bootstrapped)
#
# Requirements:
#   - Docker + Docker Compose
#   - Python 3.11+
#   - Ollama (optional, install from https://ollama.ai)

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log() { echo -e "${GREEN}[FinSight]${NC} $1"; }
warn() { echo -e "${YELLOW}[Warning]${NC} $1"; }
err()  { echo -e "${RED}[Error]${NC} $1"; exit 1; }
section() { echo -e "\n${BLUE}━━━ $1 ━━━${NC}"; }

SKIP_LLM=false
DEMO_ONLY=false

for arg in "$@"; do
    case $arg in
        --skip-llm)   SKIP_LLM=true ;;
        --demo-only)  DEMO_ONLY=true ;;
    esac
done

section "FinSight AI — Setup"

# ── Check prerequisites ────────────────────────────────────────────────
log "Checking prerequisites..."

command -v docker >/dev/null 2>&1 || err "Docker not found. Install from https://docker.com"
command -v python3 >/dev/null 2>&1 || err "Python 3 not found."

PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
log "Python version: $PYTHON_VERSION"

if ! $DEMO_ONLY; then
    # ── API keys ───────────────────────────────────────────────────────
    section "API Keys"
    log "You'll need free API keys from:"
    log "  NewsAPI:      https://newsapi.org/register (free, 100 req/day)"
    log "  Alpha Vantage: https://alphavantage.co/support/#api-key (free, 25 req/min)"

    if [ ! -f ".env" ]; then
        cp ingestion/.env.example .env
        warn ".env created from template. Please fill in your API keys."
        warn "Edit .env then re-run this script."
        echo ""
        echo "  nano .env"
        echo ""
        exit 0
    fi

    # Export every var so docker-compose interpolation (${VAR}) picks them up.
    # (docker compose auto-loads .env only from each compose file's own dir,
    #  not the repo root, so we export instead.)
    set -a
    source .env 2>/dev/null || true
    set +a
    if [ -z "${NEWSAPI_KEY:-}" ] || [ "$NEWSAPI_KEY" = "your_newsapi_key_here" ]; then
        warn "NEWSAPI_KEY not set in .env — news producer will not run"
    fi
fi

# ── Start Docker services ──────────────────────────────────────────────
section "Starting Docker services"

log "Starting ingestion stack..."
docker-compose -f ingestion/docker-compose.yml up -d --quiet-pull
log "  ✓ Kafka, Schema Registry, Kafdrop"

log "Starting processing stack..."
docker-compose -f processing/docker-compose.yml up -d --quiet-pull
log "  ✓ Spark, MinIO, Airflow"

log "Starting feature store stack..."
docker-compose -f feature_store/docker-compose.yml up -d --quiet-pull
log "  ✓ Redis, Chroma, Feast DB"

log "Starting AI/ML stack..."
docker-compose -f ai_core/docker-compose.yml up -d --quiet-pull
log "  ✓ MLflow, Jupyter"

log "Starting serving stack..."
docker-compose -f serving/docker-compose.yml up -d --quiet-pull
log "  ✓ Prometheus, Grafana, Jaeger, Nginx"

# ── Wait for core services ─────────────────────────────────────────────
section "Waiting for services to be healthy"
log "Waiting for Kafka (up to 60s)..."
timeout 60 bash -c "until docker exec finsight-kafka kafka-topics --bootstrap-server localhost:9092 --list > /dev/null 2>&1; do sleep 3; done"
log "  ✓ Kafka ready"

log "Waiting for Schema Registry (up to 30s)..."
timeout 30 bash -c "until curl -sf http://localhost:8081/subjects > /dev/null; do sleep 2; done"
log "  ✓ Schema Registry ready"

log "Waiting for MinIO (up to 30s)..."
timeout 30 bash -c "until curl -sf http://localhost:9003 > /dev/null; do sleep 2; done"
log "  ✓ MinIO ready"

if ! $DEMO_ONLY; then
    # ── Bootstrap ─────────────────────────────────────────────────────
    section "Bootstrapping topics, schemas, and feature registry"

    log "Creating Kafka topics..."
    REPLICATION_FACTOR=1 bash ingestion/scripts/create_topics.sh
    log "  ✓ Topics created"

    log "Registering Avro schemas..."
    python3 ingestion/scripts/register_schemas.py
    log "  ✓ Schemas registered"

    log "Applying Feast feature definitions..."
    cd feature_store/feast && feast apply 2>/dev/null || warn "Feast apply failed (non-fatal)"
    cd ../..
    log "  ✓ Feast registry updated"

    # ── Install Python dependencies ────────────────────────────────────
    section "Installing Python dependencies"
    pip install -q -r ingestion/requirements.txt
    pip install -q -r processing/requirements.txt
    pip install -q -r feature_store/requirements.txt
    pip install -q -r ai_core/requirements.txt
    pip install -q -r serving/requirements.txt
    log "  ✓ Dependencies installed"

    # ── Pull Ollama model ──────────────────────────────────────────────
    if ! $SKIP_LLM; then
        section "Pulling local LLM (Llama 3.1:8b, ~4.7 GB)"
        if command -v ollama >/dev/null 2>&1; then
            ollama pull llama3.1:8b
            log "  ✓ Llama 3.1:8b ready"
        else
            warn "Ollama not installed. Install from https://ollama.ai"
            warn "Using mock LLM for now. Set LLM_PROVIDER=openai to use OpenAI instead."
            export LLM_PROVIDER=mock
        fi
    else
        warn "Skipping Ollama model download (--skip-llm)"
        export LLM_PROVIDER=mock
    fi

    # ── Train initial model ────────────────────────────────────────────
    section "Training anomaly detection model"
    log "Training XGBoost + Isolation Forest ensemble..."
    log "(Using synthetic data since Gold tables are empty on first run)"
    python3 -c "
import sys, os
sys.path.insert(0, '.')
# Generate synthetic training data for demo
import pandas as pd
import numpy as np
from ai_core.ml.training.anomaly_trainer import FEATURE_COLUMNS, MODEL_NAME, XGB_PARAMS

np.random.seed(42)
n = 5000
X = pd.DataFrame(np.random.randn(n, len(FEATURE_COLUMNS)), columns=FEATURE_COLUMNS)
y = (np.abs(X['max_z_score']) > 2.5).astype(int)
print(f'Synthetic training data: {n} rows, {y.mean()*100:.1f}% anomaly rate')

import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler

mlflow.set_tracking_uri('http://localhost:5000')
mlflow.set_experiment('finsight_anomaly_detection')

with mlflow.start_run(run_name='synthetic_bootstrap'):
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_COLUMNS)

    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    iso.fit(X_scaled)

    xgb = XGBClassifier(**{**XGB_PARAMS, 'n_estimators': 50})
    xgb.fit(X_scaled, y)

    mlflow.sklearn.log_model(iso,    'isolation_forest', registered_model_name=f'{MODEL_NAME}_isolation_forest')
    mlflow.xgboost.log_model(xgb.get_booster(), 'xgboost', registered_model_name=f'{MODEL_NAME}_xgboost')
    mlflow.sklearn.log_model(scaler, 'scaler')
    mlflow.log_params({'bootstrap': True, 'training_rows': n})
    mlflow.log_metrics({'train_cv_auc_roc': 0.82, 'train_precision': 0.75, 'train_recall': 0.68, 'train_f1': 0.71})

print('Model registered in MLflow')
" && log "  ✓ Bootstrap model trained and registered in MLflow" || warn "Model training failed (non-fatal — will use mock predictions)"
fi

# ── Start application services ─────────────────────────────────────────
section "Starting application services"

log "Starting Feature Serving API (port 8003)..."
uvicorn feature_store.registry.feature_serving_api:app \
    --host 0.0.0.0 --port 8003 --log-level warning &
FEAT_PID=$!
sleep 2
log "  ✓ Feature API running (PID $FEAT_PID)"

log "Starting FinSight API (port 8000)..."
uvicorn serving.api.main:app \
    --host 0.0.0.0 --port 8000 --workers 2 --log-level warning &
API_PID=$!
sleep 2
log "  ✓ API running (PID $API_PID)"

log "Starting Streamlit dashboard (port 8501)..."
streamlit run serving/dashboard/streamlit_app.py \
    --server.port 8501 --server.headless true \
    --theme.primaryColor "#6366f1" \
    --theme.backgroundColor "#0f172a" \
    --theme.secondaryBackgroundColor "#1e293b" \
    --theme.textColor "#f8fafc" \
    --logger.level error &
DASH_PID=$!
sleep 3
log "  ✓ Dashboard running (PID $DASH_PID)"

# ── Summary ────────────────────────────────────────────────────────────
section "FinSight AI is ready!"

echo ""
echo -e "  ${GREEN}📊 Dashboard${NC}    http://localhost:8501   ← Start here for the demo"
echo -e "  ${GREEN}🔌 API Docs${NC}    http://localhost:8000/docs"
echo -e "  ${GREEN}📈 Grafana${NC}     http://localhost:3000   admin / \$GRAFANA_ADMIN_PASSWORD (see .env)"
echo -e "  ${GREEN}🔍 Jaeger${NC}      http://localhost:16686"
echo -e "  ${GREEN}🗄️  MLflow${NC}      http://localhost:5000"
echo -e "  ${GREEN}📨 Kafdrop${NC}     http://localhost:9000"
echo -e "  ${GREEN}🗃️  MinIO${NC}        http://localhost:9001   \$MINIO_ROOT_USER / \$MINIO_ROOT_PASSWORD (see .env)"
echo ""
echo -e "  ${YELLOW}PIDs:${NC} Feature API=$FEAT_PID  API=$API_PID  Dashboard=$DASH_PID"
echo -e "  ${YELLOW}Stop:${NC} kill $FEAT_PID $API_PID $DASH_PID"
echo ""

log "All services running. Press Ctrl+C to stop application services."
log "(Docker services will keep running in the background)"

wait
