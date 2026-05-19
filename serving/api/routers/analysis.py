"""
api/routers/analysis.py

Analysis endpoints — the primary consumer-facing routes.

POST /analyse/submit        → Submit analysis job (async, returns job_id in < 100ms)
GET  /analyse/stream/{id}   → Server-Sent Events stream of agent progress
GET  /analyse/result/{id}   → Poll for final structured result
GET  /analyse/history       → Recent analysis jobs for this session
DELETE /analyse/{id}        → Cancel a running job

SSE streaming design:
  Each LangGraph agent node writes a progress event to Redis pub/sub.
  The SSE endpoint subscribes and forwards events in real time.
  Client sees: "Research Agent: Found 12 articles about NVDA Q4 earnings..."
  This makes the Streamlit demo viscerally impressive — you watch the agents think.

Interview talking point:
  "I chose Server-Sent Events over WebSockets for the streaming endpoint
   because analysis is unidirectional — the server sends progress, the client
   never needs to respond mid-stream. SSE is simpler (standard HTTP, automatic
   reconnect), works through proxies, and is natively supported in every browser
   and the Python httpx client. WebSockets would have been overengineering."
"""
import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Optional, AsyncIterator

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("finsight.api.analysis")

router = APIRouter()

# ── Request / Response models ─────────────────────────────────────────────────

class AnalysisRequest(BaseModel):
    query:   str       = Field(..., min_length=10, max_length=500,
                               example="Analyse NVDA for signs of overvaluation and earnings momentum")
    symbols: list[str] = Field(..., min_length=1, max_length=10,
                               example=["NVDA"])
    mode:    str       = Field(default="full",
                               pattern="^(full|quick|anomaly_only)$",
                               description="full=all 6 agents, quick=sentiment+anomaly, anomaly_only=XGBoost only")

class AnalysisJobResponse(BaseModel):
    job_id:     str
    status:     str
    poll_url:   str
    stream_url: str
    submitted_at: str


# ── Job storage (Redis-backed) ────────────────────────────────────────────────

def _get_redis():
    """Lazy Redis client — imported here to avoid startup failures."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    from feature_store.redis.client.redis_client import get_redis_client
    return get_redis_client()


def _job_key(job_id: str) -> str:
    return f"finsight:prod:job:{job_id}"


def _set_job_status(job_id: str, status: dict, ttl: int = 3600) -> None:
    try:
        redis = _get_redis()
        redis._redis.setex(_job_key(job_id), ttl, json.dumps(status).encode())
    except Exception as exc:
        logger.warning("Failed to write job status: %s", exc)


def _get_job_status(job_id: str) -> Optional[dict]:
    try:
        redis = _get_redis()
        raw = redis._redis.get(_job_key(job_id))
        return json.loads(raw) if raw else None
    except Exception:
        return None


def _publish_progress(job_id: str, agent: str, message: str, progress: float) -> None:
    """Publish progress event to Redis pub/sub for SSE streaming."""
    try:
        redis = _get_redis()
        event = json.dumps({
            "job_id":    job_id,
            "agent":     agent,
            "message":   message,
            "progress":  progress,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        redis._redis.publish(f"finsight:job:progress:{job_id}", event)
    except Exception:
        pass  # Progress events are best-effort


# ── Background job runner ─────────────────────────────────────────────────────

async def _run_analysis_job(
    job_id: str,
    query: str,
    symbols: list[str],
    mode: str,
) -> None:
    """
    Background coroutine that runs the LangGraph workflow and writes results to Redis.
    Publishes SSE progress events after each agent completes.
    """
    t0 = time.monotonic()
    _set_job_status(job_id, {
        "status": "running", "progress": 0.05,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "query": query, "symbols": symbols,
    })

    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

        if mode == "anomaly_only":
            # Skip LangGraph — direct XGBoost inference
            _publish_progress(job_id, "AnomalyAgent", "Running XGBoost ensemble...", 0.3)
            from ai_core.ml.inference.anomaly_inference import predict_anomaly

            loop = asyncio.get_running_loop()
            results = {}
            for sym in symbols:
                results[sym] = await loop.run_in_executor(None, predict_anomaly, sym)

            _publish_progress(job_id, "AnomalyAgent", "Anomaly detection complete", 1.0)
            _set_job_status(job_id, {
                "status": "complete", "progress": 1.0,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "result": {"anomaly_results": results, "mode": "anomaly_only"},
                "started_at": datetime.now(timezone.utc).isoformat(),
            })
            return

        # Full LangGraph workflow
        from ai_core.orchestration.langgraph_workflow import build_workflow, make_initial_state

        agent_progress = {
            "research": 0.15, "rag": 0.30, "sql": 0.45,
            "sentiment": 0.60, "anomaly": 0.75, "report": 0.95,
        }

        # Monkey-patch the supervisor to emit progress events
        # In production: use LangGraph callbacks / event streaming
        initial_state = make_initial_state(query, symbols)
        workflow = build_workflow()

        # Stream through the workflow, emitting progress after each agent
        loop = asyncio.get_running_loop()

        def _run_with_progress():
            from langgraph.graph import END
            config = {"configurable": {"thread_id": job_id}, "recursion_limit": 50}

            for event in workflow.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, node_output in event.items():
                    if node_name in agent_progress:
                        progress = agent_progress[node_name]
                        completed = node_output.get("completed_agents", [])
                        last = completed[-1] if completed else node_name
                        _publish_progress(
                            job_id, f"{last.title()}Agent",
                            f"{last.title()} Agent analysis complete",
                            progress,
                        )
                        _set_job_status(job_id, {
                            "status":    "running",
                            "progress":  progress,
                            "completed": completed,
                            "started_at": datetime.now(timezone.utc).isoformat(),
                        })
            return workflow.get_state(config).values

        final_state = await loop.run_in_executor(None, _run_with_progress)

        elapsed = time.monotonic() - t0
        _publish_progress(job_id, "ReportAgent", "Analysis complete ✓", 1.0)
        _set_job_status(job_id, {
            "status":    "complete",
            "progress":  1.0,
            "elapsed_s": round(elapsed, 2),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "result": {
                "final_report":       final_state.get("final_report", {}),
                "sentiment_analysis": final_state.get("sentiment_analysis", {}),
                "anomaly_results":    final_state.get("anomaly_results", {}),
                "sql_metrics":        final_state.get("sql_metrics", {}),
                "research_findings":  final_state.get("research_findings", {}),
                "completed_agents":   final_state.get("completed_agents", []),
                "error_log":          final_state.get("error_log", []),
            },
        }, ttl=7200)

        logger.info("Job %s complete: %.1fs", job_id, elapsed)

    except Exception as exc:
        logger.error("Job %s failed: %s", job_id, exc, exc_info=True)
        _publish_progress(job_id, "System", f"Job failed: {str(exc)[:100]}", 0.0)
        _set_job_status(job_id, {
            "status": "failed", "progress": 0.0,
            "error": str(exc)[:500],
            "started_at": datetime.now(timezone.utc).isoformat(),
        })


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post(
    "/submit",
    response_model=AnalysisJobResponse,
    summary="Submit a financial analysis job",
)
async def submit_analysis(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
) -> AnalysisJobResponse:
    """
    Submit an analysis request. Returns a job_id in < 100ms.
    Use the stream_url for real-time progress or poll_url for final result.
    """
    job_id = uuid.uuid4().hex[:10]
    submitted_at = datetime.now(timezone.utc).isoformat()

    _set_job_status(job_id, {
        "status": "pending", "progress": 0.0,
        "query": request.query, "symbols": request.symbols,
        "started_at": submitted_at,
    })

    background_tasks.add_task(
        _run_analysis_job, job_id, request.query, request.symbols, request.mode
    )

    logger.info("Job submitted: %s | query=%s | symbols=%s | mode=%s",
                job_id, request.query[:60], request.symbols, request.mode)

    return AnalysisJobResponse(
        job_id=job_id,
        status="pending",
        poll_url=f"/analyse/result/{job_id}",
        stream_url=f"/analyse/stream/{job_id}",
        submitted_at=submitted_at,
    )


@router.get("/result/{job_id}", summary="Poll for analysis results")
async def get_result(job_id: str) -> JSONResponse:
    """
    Poll for the result of an analysis job.
    Returns status, progress (0.0–1.0), and the result when complete.
    """
    status = _get_job_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return JSONResponse(status)


@router.get("/stream/{job_id}", summary="Server-Sent Events stream of agent progress")
async def stream_progress(job_id: str, request: Request) -> StreamingResponse:
    """
    SSE stream of agent progress events.
    Each event contains: agent name, progress (0–1), and a human-readable message.

    Connect with: EventSource('/analyse/stream/{job_id}')
    or: httpx.AsyncClient().stream('GET', url)
    """
    async def event_generator() -> AsyncIterator[str]:
        """Subscribe to Redis pub/sub and forward events as SSE."""
        try:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
            from feature_store.redis.client.redis_client import get_redis_client

            redis = get_redis_client()
            pubsub = redis._redis.pubsub()
            channel = f"finsight:job:progress:{job_id}"
            pubsub.subscribe(channel)

            # Send initial status
            current = _get_job_status(job_id) or {}
            yield f"data: {json.dumps({'agent': 'System', 'message': 'Connected', 'progress': current.get('progress', 0)})}\n\n"

            timeout = 360    # 6-minute SSE timeout (Ollama analysis ~3-4min + buffer)
            deadline = time.monotonic() + timeout

            while time.monotonic() < deadline:
                # Check if client disconnected
                if await request.is_disconnected():
                    break

                message = pubsub.get_message(ignore_subscribe_messages=True, timeout=0.1)
                if message and message["type"] == "message":
                    yield f"data: {message['data'].decode()}\n\n"

                    # Check if job is complete
                    data = json.loads(message["data"])
                    if data.get("progress", 0) >= 1.0:
                        yield f"data: {json.dumps({'agent': 'System', 'message': 'Stream complete', 'done': True})}\n\n"
                        break

                await asyncio.sleep(0.1)

            pubsub.unsubscribe(channel)

        except Exception as exc:
            logger.error("SSE stream error for job %s: %s", job_id, exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",        # Disable Nginx buffering for SSE
            "Connection": "keep-alive",
        },
    )


@router.get("/history", summary="Recent analysis jobs")
async def get_history() -> JSONResponse:
    """Return a list of recent job IDs and their status (for dashboard display)."""
    try:
        redis = _get_redis()
        keys = redis._redis.keys("finsight:prod:job:*")
        jobs = []
        for key in keys[:20]:   # Last 20 jobs
            raw = redis._redis.get(key)
            if raw:
                data = json.loads(raw)
                job_id = key.decode().split(":")[-1]
                jobs.append({
                    "job_id":     job_id,
                    "status":     data.get("status"),
                    "progress":   data.get("progress"),
                    "symbols":    data.get("symbols", []),
                    "started_at": data.get("started_at"),
                    "elapsed_s":  data.get("elapsed_s"),
                })
        return JSONResponse({"jobs": sorted(jobs, key=lambda j: j.get("started_at",""), reverse=True)})
    except Exception as exc:
        return JSONResponse({"jobs": [], "error": str(exc)})
