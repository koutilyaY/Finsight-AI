"""
api/main.py

FinSight AI — Primary FastAPI Serving Application.

This is the public-facing API that ties all four layers together:
  - Feature Store (Redis, Feast)
  - Vector Store (Chroma / Pinecone)
  - AI/ML Core (LangGraph workflow, XGBoost inference)
  - Observability (Prometheus, Jaeger, structured logging)

Design decisions:
  - Async throughout: FastAPI + async endpoints + background tasks
  - OpenTelemetry: every request gets a trace_id propagated to all services
  - Rate limiting: per-IP sliding window via Redis (prevents API abuse)
  - Request logging: structured JSON logs with trace_id for log correlation
  - Graceful degradation: each endpoint returns partial results on failure

Interview talking point:
  "I used OpenTelemetry rather than a vendor-specific SDK because it's the
   CNCF standard and means we can send traces to Jaeger locally, Datadog in
   staging, and Honeycomb in production just by changing the exporter config.
   No code changes. That's the kind of infrastructure thinking that senior
   engineers look for."
"""
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

# Add serving/ to path so `from api.routers import ...` resolves correctly
# when uvicorn is launched from the FinsightAI project root.
_serving_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_project_root = os.path.dirname(_serving_dir)
for _p in (_serving_dir, _project_root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import uvicorn
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import make_asgi_app, Counter, Histogram, Gauge
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as _JaegerExporter
except ImportError:
    _JaegerExporter = None

from api.routers import analysis, anomaly, features, health
from api.middleware.logging_middleware import RequestLoggingMiddleware
from api.middleware.rate_limit import RateLimitMiddleware

logger = logging.getLogger("finsight.api")

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "finsight_api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status_code"],
)
REQUEST_LATENCY = Histogram(
    "finsight_api_request_duration_seconds",
    "API request latency",
    ["method", "endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
)
ACTIVE_REQUESTS = Gauge(
    "finsight_api_active_requests",
    "Currently active API requests",
)
ANALYSIS_JOBS = Gauge(
    "finsight_analysis_jobs_total",
    "Total analysis jobs by status",
    ["status"],
)


# ── OpenTelemetry setup ───────────────────────────────────────────────────────

def setup_tracing() -> None:
    """Configure OpenTelemetry with OTLP exporter (Jaeger accepts OTLP natively)."""
    otlp_endpoint = os.environ.get("JAEGER_ENDPOINT", "http://localhost:4318/v1/traces")

    resource = Resource.create({"service.name": "finsight-api", "service.version": "1.0.0"})
    provider = TracerProvider(resource=resource)

    try:
        if _JaegerExporter is not None:
            exporter = _JaegerExporter(endpoint=otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("OTLP tracing configured: %s", otlp_endpoint)
        else:
            logger.warning("OTLP exporter not available — tracing disabled")
    except Exception as exc:
        logger.warning("Tracing setup failed (non-fatal): %s", exc)

    trace.set_tracer_provider(provider)


# ── Application lifecycle ─────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    # Startup
    logger.info("FinSight API starting up...")
    setup_tracing()

    # Pre-warm model cache (load XGBoost from MLflow once, not on first request)
    try:
        import asyncio
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _prewarm_models)
    except Exception as exc:
        logger.warning("Model pre-warm failed (non-fatal): %s", exc)

    logger.info("FinSight API ready")
    yield

    # Shutdown
    logger.info("FinSight API shutting down...")


def _prewarm_models() -> None:
    """Load ML models into memory on startup so first inference isn't slow."""
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
        from ai_core.ml.inference.anomaly_inference import _load_models
        _load_models()
        logger.info("Models pre-warmed successfully")
    except Exception as exc:
        logger.warning("Model pre-warm skipped: %s", exc)


# ── App construction ──────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="FinSight AI API",
        description=(
            "Production financial intelligence API. "
            "Powered by LangGraph multi-agent system, XGBoost anomaly detection, "
            "and RAG over 500K+ financial documents."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── Middleware (order matters — outermost added last) ─────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],          # Restrict in prod to known origins
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=60,       # 60 req/min per IP
        burst_size=20,                # Allow bursts up to 20
    )

    # ── Prometheus metrics endpoint ───────────────────────────────────────
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    # ── Routers ───────────────────────────────────────────────────────────
    app.include_router(health.router,    prefix="",           tags=["health"])
    app.include_router(analysis.router,  prefix="/analyse",   tags=["analysis"])
    app.include_router(anomaly.router,   prefix="/anomaly",   tags=["anomaly"])
    app.include_router(features.router,  prefix="/features",  tags=["features"])

    # ── Per-request metrics middleware ────────────────────────────────────
    @app.middleware("http")
    async def track_request_metrics(request: Request, call_next):
        ACTIVE_REQUESTS.inc()
        start = time.monotonic()
        response = await call_next(request)
        elapsed = time.monotonic() - start

        # Normalise path (replace path params with placeholders)
        path = request.url.path
        for param in ["job_id", "symbol"]:
            if param in request.path_params:
                path = path.replace(request.path_params[param], f"{{{param}}}")

        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=path,
            status_code=response.status_code,
        ).inc()
        REQUEST_LATENCY.labels(
            method=request.method,
            endpoint=path,
        ).observe(elapsed)
        ACTIVE_REQUESTS.dec()
        return response

    # OpenTelemetry auto-instrumentation
    FastAPIInstrumentor.instrument_app(app)

    return app


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        workers=int(os.environ.get("WORKERS", "4")),
        log_level="info",
        access_log=True,
        reload=os.environ.get("ENVIRONMENT") == "development",
    )
