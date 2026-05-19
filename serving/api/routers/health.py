"""
api/routers/health.py  |  anomaly.py  |  features.py
Combined into one file for brevity — split in production.
"""
import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

logger = logging.getLogger("finsight.api.routers")

# ── Health router ─────────────────────────────────────────────────────────────
router = APIRouter()


@router.get("/health", summary="System health check", tags=["health"])
async def health() -> JSONResponse:
    """
    Aggregated health check across all FinSight dependencies.
    Used by Kubernetes liveness probe and Grafana health panel.
    Returns 200 if all critical services are healthy, 503 if any are degraded.
    """
    checks = {}
    overall_healthy = True

    # Redis
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        from feature_store.redis.client.redis_client import get_redis_client
        client = get_redis_client()
        redis_ok = client.ping()
        memory = client.get_memory_stats()
        checks["redis"] = {
            "healthy":      redis_ok,
            "memory_mb":    memory.get("used_memory_mb", 0),
            "hit_rate":     round(client.get_cache_hit_rate(), 3),
            "evicted_keys": memory.get("evicted_keys", 0),
        }
        if not redis_ok:
            overall_healthy = False
    except Exception as e:
        checks["redis"] = {"healthy": False, "error": str(e)}
        overall_healthy = False

    # Vector store (Chroma)
    try:
        from feature_store.vector.stores.vector_store_client import get_vector_client
        vc = get_vector_client()
        vector_ok = vc.health()
        checks["vector_store"] = {
            "healthy":     vector_ok,
            "collections": vc.collection_stats() if vector_ok else {},
        }
    except Exception as e:
        checks["vector_store"] = {"healthy": False, "error": str(e)}

    # MLflow
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        mlflow.tracking.MlflowClient().search_experiments(max_results=1)
        checks["mlflow"] = {"healthy": True}
    except Exception as e:
        checks["mlflow"] = {"healthy": False, "error": str(e)[:100]}

    # Feature API
    try:
        import requests as req
        r = req.get(
            f"{os.environ.get('FEATURE_API_URL', 'http://feature-server:8003')}/health",
            timeout=3,
        )
        checks["feature_api"] = {"healthy": r.status_code == 200}
    except Exception as e:
        checks["feature_api"] = {"healthy": False, "error": str(e)[:100]}

    return JSONResponse(
        status_code=200 if overall_healthy else 503,
        content={
            "status":     "healthy" if overall_healthy else "degraded",
            "version":    "1.0.0",
            "checks":     checks,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        },
    )


@router.get("/ready", summary="Kubernetes readiness probe", tags=["health"])
async def ready() -> JSONResponse:
    """Lightweight readiness check — only verifies critical path (Redis + model)."""
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        from feature_store.redis.client.redis_client import get_redis_client
        redis_ok = get_redis_client().ping()
        return JSONResponse(
            status_code=200 if redis_ok else 503,
            content={"ready": redis_ok},
        )
    except Exception as e:
        return JSONResponse(status_code=503, content={"ready": False, "error": str(e)})


# ── Anomaly router ────────────────────────────────────────────────────────────
anomaly_router = APIRouter(prefix="/anomaly", tags=["anomaly"])


@anomaly_router.get("/{symbol}", summary="Real-time anomaly check for a symbol")
async def get_anomaly(symbol: str) -> JSONResponse:
    """
    Run XGBoost + Isolation Forest anomaly detection for a symbol.
    P99 latency: < 10ms (Redis cache hit) / < 100ms (model inference).

    Returns: is_anomaly, ensemble_score, severity, top-5 SHAP features.
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    from ai_core.ml.inference.anomaly_inference import predict_anomaly

    t0 = time.monotonic()
    result = predict_anomaly(symbol.upper())
    result["api_latency_ms"] = round((time.monotonic() - t0) * 1000, 2)
    return JSONResponse(result)


@anomaly_router.get("/batch/scan", summary="Scan all watchlist symbols for anomalies")
async def batch_anomaly_scan(min_score: float = 0.65) -> JSONResponse:
    """
    Run anomaly detection across the full watchlist and return flagged symbols.
    Used by the Streamlit dashboard for the "Anomaly Scanner" panel.
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    from ai_core.ml.inference.anomaly_inference import predict_anomaly

    WATCHLIST = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
        "JPM", "V", "MA", "WMT", "JNJ", "XOM", "PG", "CVX",
        "HD", "BAC", "KO", "PEP", "AVGO",
    ]

    flagged = []
    for symbol in WATCHLIST:
        try:
            result = predict_anomaly(symbol)
            if result.get("ensemble_score", 0) >= min_score:
                flagged.append({
                    "symbol":   symbol,
                    "score":    result["ensemble_score"],
                    "severity": result["severity"],
                    "is_anomaly": result["is_anomaly"],
                    "top_feature": (
                        result["shap_explanation"][0]["feature"]
                        if result.get("shap_explanation") else "unknown"
                    ),
                })
        except Exception:
            pass

    flagged.sort(key=lambda x: x["score"], reverse=True)
    return JSONResponse({
        "symbols_scanned": len(WATCHLIST),
        "flagged":         len(flagged),
        "min_score":       min_score,
        "results":         flagged,
    })


# ── Features router ───────────────────────────────────────────────────────────
features_router = APIRouter(prefix="/features", tags=["features"])


@features_router.get("/rankings", summary="Top symbols by sentiment index")
async def get_sentiment_rankings(n: int = 10) -> JSONResponse:
    """Return top N most bullish and N most bearish symbols by sentiment_index."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    import requests as req
    import datetime

    today = datetime.date.today().isoformat()
    feature_url = os.environ.get("FEATURE_API_URL", "http://feature-server:8003")

    try:
        bullish  = req.get(f"{feature_url}/rankings/sentiment_index",
                           params={"n": n, "date": today, "order": "desc"}, timeout=5).json()
        bearish  = req.get(f"{feature_url}/rankings/sentiment_index",
                           params={"n": n, "date": today, "order": "asc"}, timeout=5).json()
        return JSONResponse({"bullish": bullish, "bearish": bearish, "date": today})
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))
