"""
scripts/serve_api.py

FastAPI serving layer — exposes FinSight's AI workflow as an HTTP API.

Endpoints:
  POST /analyse          → Run full multi-agent analysis (async, returns job_id)
  GET  /results/{job_id} → Poll for results (streaming or polling)
  POST /anomaly/{symbol} → Quick anomaly check (bypasses full workflow)
  GET  /models           → Current model versions and quality metrics
  GET  /health           → System health (LLM, Redis, MLflow)

Design: async job pattern for the full workflow (takes 30-60s).
  Client POSTs → gets job_id back in < 100ms
  Client polls GET /results/{job_id} every 2s
  Results stored in Redis with 1-hour TTL

Quick anomaly: synchronous (< 5ms from Redis cache, < 100ms on cache miss).
Used by Streamlit dashboard for real-time symbol monitoring.
"""
import asyncio
import logging
import os
import time
import uuid
from typing import Optional

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("finsight.api")

app = FastAPI(
    title="FinSight AI Analysis API",
    description="Multi-agent financial intelligence powered by LangGraph + XGBoost",
    version="1.0.0",
)


# ── Request models ────────────────────────────────────────────────────────────

class AnalysisRequest(BaseModel):
    query:   str        = Field(..., min_length=10, max_length=500,
                                example="Analyse NVDA for earnings momentum")
    symbols: list[str]  = Field(..., min_length=1, max_length=10,
                                example=["NVDA"])


class JobStatus(BaseModel):
    job_id:    str
    status:    str     # pending | running | complete | failed
    progress:  float   # 0.0 - 1.0
    result:    Optional[dict] = None
    error:     Optional[str]  = None
    started_at:str
    elapsed_s: Optional[float] = None


# ── Background job execution ──────────────────────────────────────────────────

async def _run_workflow_job(job_id: str, query: str, symbols: list[str]) -> None:
    """
    Background task: runs the LangGraph workflow and stores results in Redis.
    """
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from redis.client.redis_client import get_redis_client

    redis_client = get_redis_client()

    # Mark job as running
    redis_client._redis.setex(
        f"finsight:job:{job_id}",
        3600,  # 1 hour TTL
        __import__("json").dumps({
            "status": "running", "progress": 0.1,
            "started_at": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat(),
        }).encode()
    )

    t0 = time.monotonic()
    try:
        # Import here to avoid slow module-level import
        from orchestration.langgraph_workflow import run_analysis

        # Run in thread pool (LangGraph is synchronous)
        loop = asyncio.get_event_loop()
        final_state = await loop.run_in_executor(
            None,
            lambda: run_analysis(query, symbols, thread_id=job_id)
        )

        elapsed = time.monotonic() - t0
        result = {
            "status":     "complete",
            "progress":   1.0,
            "elapsed_s":  round(elapsed, 2),
            "started_at": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat(),
            "result": {
                "final_report":       final_state.get("final_report", {}),
                "sentiment_analysis": final_state.get("sentiment_analysis", {}),
                "anomaly_results":    final_state.get("anomaly_results", {}),
                "sql_metrics":        final_state.get("sql_metrics", {}),
                "completed_agents":   final_state.get("completed_agents", []),
                "error_log":          final_state.get("error_log", []),
            },
        }
        redis_client._redis.setex(
            f"finsight:job:{job_id}", 3600,
            __import__("json").dumps(result).encode()
        )
        logger.info("Job %s complete: %.1fs", job_id, elapsed)

    except Exception as exc:
        logger.error("Job %s failed: %s", job_id, exc, exc_info=True)
        redis_client._redis.setex(
            f"finsight:job:{job_id}", 3600,
            __import__("json").dumps({
                "status": "failed",
                "progress": 0.0,
                "error": str(exc),
                "started_at": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ).isoformat(),
            }).encode()
        )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/analyse", summary="Start a multi-agent financial analysis")
async def start_analysis(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
) -> JSONResponse:
    """
    Submit an analysis request. Returns job_id immediately.
    Poll GET /results/{job_id} for results (typically ready in 30-90s).
    """
    job_id = str(uuid.uuid4())[:8]   # Short ID for readability
    background_tasks.add_task(
        _run_workflow_job, job_id, request.query, request.symbols
    )
    logger.info("Analysis job submitted: %s | query=%s", job_id, request.query[:60])
    return JSONResponse({
        "job_id":  job_id,
        "status":  "pending",
        "poll_url": f"/results/{job_id}",
        "note":    "Results typically ready in 30-90 seconds",
    })


@app.get("/results/{job_id}", summary="Poll for analysis results")
async def get_results(job_id: str) -> JSONResponse:
    """Poll for the result of a submitted analysis job."""
    import sys, json
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from redis.client.redis_client import get_redis_client

    redis_client = get_redis_client()
    raw = redis_client._redis.get(f"finsight:job:{job_id}")

    if raw is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    return JSONResponse(json.loads(raw))


@app.post("/anomaly/{symbol}", summary="Quick anomaly check for a symbol")
async def quick_anomaly(symbol: str) -> JSONResponse:
    """
    Run anomaly detection for a single symbol.
    Synchronous — returns in < 10ms (cached) or < 100ms (uncached).
    """
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from ml.inference.anomaly_inference import predict_anomaly

    result = predict_anomaly(symbol.upper())
    return JSONResponse(result)


@app.get("/models", summary="Model registry status")
async def model_status() -> JSONResponse:
    """Return current model versions, quality metrics, and staging vs production comparison."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    try:
        from ml.registry.model_registry import ModelRegistry
        registry = ModelRegistry()
        return JSONResponse({
            "models":      registry.list_model_versions(stage="Production"),
            "comparison":  registry.compare_staging_vs_production(),
        })
    except Exception as exc:
        return JSONResponse({"error": str(exc)})


@app.get("/health", summary="System health check")
async def health() -> JSONResponse:
    """Check health of all FinSight AI dependencies."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    checks = {}

    # Redis
    try:
        from redis.client.redis_client import get_redis_client
        checks["redis"] = {"healthy": get_redis_client().ping()}
    except Exception as e:
        checks["redis"] = {"healthy": False, "error": str(e)}

    # Ollama / OpenAI
    try:
        from config.agent_config import get_llm, LLM_PROVIDER
        llm = get_llm()
        llm.invoke("ping")
        checks["llm"] = {"healthy": True, "provider": LLM_PROVIDER}
    except Exception as e:
        checks["llm"] = {"healthy": False, "error": str(e)}

    # MLflow
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        client = mlflow.tracking.MlflowClient()
        client.search_experiments()
        checks["mlflow"] = {"healthy": True}
    except Exception as e:
        checks["mlflow"] = {"healthy": False, "error": str(e)}

    all_healthy = all(v.get("healthy") for v in checks.values())
    return JSONResponse(
        status_code=200 if all_healthy else 503,
        content={"status": "healthy" if all_healthy else "degraded", **checks},
    )


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(app, host="0.0.0.0", port=8004, log_level="info")
