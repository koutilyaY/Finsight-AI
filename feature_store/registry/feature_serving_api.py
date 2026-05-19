"""
registry/feature_serving_api.py

FastAPI feature serving endpoint — the interface between the feature store
and all consumers (ML models, LangGraph agents, Streamlit dashboard).

Endpoints:
  GET  /features/{symbol}              → Online features for one symbol (Redis)
  POST /features/batch                 → Online features for N symbols (pipeline)
  POST /features/historical            → Offline features for training (Spark + Feast)
  GET  /vector/search                  → Semantic search (RAG retriever)
  GET  /rankings/{metric}              → Top N symbols by metric (Redis sorted set)
  GET  /health                         → Service health + Redis/Chroma stats

Why a separate serving API instead of Feast's built-in feature server?
  - Feast feature server only serves Feast-materialised features
  - Our Redis client adds custom bundles (faster batch reads, sorted sets)
  - We need a unified endpoint for both feature retrieval AND vector search
  - FastAPI gives us request validation, async, and OpenAPI docs for free

P99 latency targets:
  /features/{symbol}  → < 10ms (Redis HGETALL)
  /features/batch     → < 20ms for 20 symbols (Redis pipeline)
  /vector/search      → < 200ms (Chroma ANN + cross-encoder rerank)

Interview talking point:
  "The feature serving API was the integration point that made the AI layer
   possible. Each LangGraph agent tool calls this API rather than directly
   reading from Redis or Chroma — that means I can swap the backend (e.g.
   Redis → DynamoDB, Chroma → Pinecone) without touching any agent code."
"""
import logging
import os
import sys
import time
from typing import Optional

# Ensure project root is on sys.path so feature_store.* imports resolve
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("finsight.feature_server")

app = FastAPI(
    title="FinSight Feature Serving API",
    description="Online feature retrieval + semantic search for FinSight AI agents.",
    version="1.0.0",
    docs_url="/docs",
)


# ── Request / Response models ────────────────────────────────────────────────

class BatchFeatureRequest(BaseModel):
    symbols:      list[str] = Field(..., min_length=1, max_length=100)
    service_name: str       = Field(default="sentiment_agent_feature_service")


class HistoricalFeatureRequest(BaseModel):
    entity_rows: list[dict] = Field(
        ...,
        description="List of {symbol, event_timestamp} dicts for point-in-time join.",
        example=[
            {"symbol": "AAPL", "event_timestamp": "2024-01-15T14:30:00Z"},
            {"symbol": "MSFT", "event_timestamp": "2024-01-15T14:30:00Z"},
        ]
    )
    feature_service: str = Field(default="xgboost_anomaly_feature_service")


class VectorSearchRequest(BaseModel):
    query:      str            = Field(..., min_length=3, max_length=500)
    symbol:     Optional[str]  = None
    doc_types:  list[str]      = Field(default=["news", "sec_filing"])
    top_k:      int            = Field(default=5, ge=1, le=20)
    min_score:  float          = Field(default=0.3, ge=0.0, le=1.0)


# ── Startup / lifecycle ───────────────────────────────────────────────────────

@app.on_event("startup")
async def startup() -> None:
    """Initialise singletons on startup so first request isn't slow."""
    from feature_store.redis.client.redis_client import get_redis_client
    from feature_store.vector.stores.vector_store_client import get_vector_client

    client = get_redis_client()
    if not client.ping():
        logger.error("Redis not reachable on startup")
    else:
        logger.info("Redis connected: memory=%s", client.get_memory_stats())

    vector_client = get_vector_client()
    if not vector_client.health():
        logger.warning("Vector store not reachable on startup")
    else:
        stats = vector_client.collection_stats()
        logger.info("Vector store connected: %s", stats)


# ── Feature endpoints ─────────────────────────────────────────────────────────

@app.get(
    "/features/{symbol}",
    summary="Online features for a single symbol",
    response_description="Feature bundle from Redis",
)
async def get_symbol_features(
    symbol:       str,
    service_name: str = Query(default="sentiment_agent_feature_service"),
) -> JSONResponse:
    """
    Retrieve the online feature bundle for a symbol from Redis.
    P99 target: < 10ms.

    Returns 404 if features haven't been materialised for this symbol.
    Returns 503 if Redis is unavailable.
    """
    from feature_store.redis.client.redis_client import get_redis_client

    t0 = time.monotonic()
    client = get_redis_client()

    bundle = client.get_feature_bundle(symbol=symbol.upper(), service_name=service_name)
    latency_ms = (time.monotonic() - t0) * 1000

    if bundle is None:
        raise HTTPException(
            status_code=404,
            detail=f"No features found for {symbol.upper()} / {service_name}. "
                   f"Run materialise_features.py to populate the online store."
        )

    return JSONResponse(content={
        "symbol":       symbol.upper(),
        "service":      service_name,
        "features":     bundle,
        "latency_ms":   round(latency_ms, 2),
    })


@app.post(
    "/features/batch",
    summary="Online features for multiple symbols in one call",
)
async def get_batch_features(request: BatchFeatureRequest) -> JSONResponse:
    """
    Retrieve feature bundles for up to 100 symbols in one Redis pipeline call.
    P99 target: < 20ms for 20 symbols.
    """
    from feature_store.redis.client.redis_client import get_redis_client

    t0 = time.monotonic()
    client = get_redis_client()

    results = client.get_feature_bundles_batch(
        symbols=[s.upper() for s in request.symbols],
        service_name=request.service_name,
    )
    latency_ms = (time.monotonic() - t0) * 1000

    hits    = sum(1 for v in results.values() if v is not None)
    misses  = len(request.symbols) - hits

    return JSONResponse(content={
        "service":    request.service_name,
        "results":    results,
        "hits":       hits,
        "misses":     misses,
        "latency_ms": round(latency_ms, 2),
    })


@app.post(
    "/features/historical",
    summary="Point-in-time correct historical features for model training",
)
async def get_historical_features(request: HistoricalFeatureRequest) -> JSONResponse:
    """
    Retrieve historical features with point-in-time correctness via Feast.

    This is the endpoint used when training ML models — ensures no future
    data leakage by joining features 'as of' each event_timestamp.

    Note: This triggers a Spark job and is slow (10–60 seconds).
    Only call from training pipelines, not from inference paths.
    """
    try:
        import feast
        import pandas as pd

        store = feast.FeatureStore(
            repo_path=os.environ.get("FEAST_REPO", "/app/feast")
        )

        entity_df = pd.DataFrame(request.entity_rows)
        entity_df["event_timestamp"] = pd.to_datetime(
            entity_df["event_timestamp"], utc=True
        )

        t0 = time.monotonic()
        training_df = store.get_historical_features(
            entity_df=entity_df,
            features=store.get_feature_service(request.feature_service),
        ).to_df()
        elapsed_s = time.monotonic() - t0

        # Replace NaN with None for JSON serialisation
        result_records = training_df.where(training_df.notna(), None).to_dict(orient="records")

        return JSONResponse(content={
            "feature_service":  request.feature_service,
            "rows":             len(result_records),
            "features":         result_records,
            "elapsed_s":        round(elapsed_s, 2),
        })

    except Exception as exc:
        logger.error("Historical feature retrieval failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ── Vector search endpoint ────────────────────────────────────────────────────

@app.post(
    "/vector/search",
    summary="Semantic search over financial documents",
)
async def vector_search(request: VectorSearchRequest) -> JSONResponse:
    """
    Semantic similarity search over embedded financial documents.
    Used by the LangGraph RAG Agent to retrieve relevant context before LLM generation.

    Pipeline: query → embedding → ANN search → cross-encoder rerank → context assembly
    P99 target: < 200ms (Chroma local) / < 80ms (Pinecone serverless)
    """
    from feature_store.vector.retrieval.rag_retriever import RAGRetriever

    retriever = RAGRetriever()
    result = retriever.retrieve(
        query=      request.query,
        symbol=     request.symbol,
        doc_types=  request.doc_types,
        top_k=      request.top_k,
        min_score=  request.min_score,
    )

    return JSONResponse(content={
        "query":     request.query,
        "symbol":    request.symbol,
        "context":   result.context_text,
        "chunks": [
            {
                "doc_id":      c.doc_id,
                "doc_type":    c.doc_type,
                "symbol":      c.symbol,
                "title":       c.title,
                "source":      c.source,
                "published_at":c.published_at,
                "score":       c.score,
                "text_preview":c.chunk_text[:300],
            }
            for c in result.reranked_chunks
        ],
        "metadata":        result.metadata,
        "retrieval_ms":    result.retrieval_ms,
        "rerank_ms":       result.rerank_ms,
    })


# ── Rankings endpoint ─────────────────────────────────────────────────────────

@app.get(
    "/rankings/{metric}",
    summary="Top N symbols ranked by a metric",
)
async def get_rankings(
    metric: str,
    date:   str = Query(default="today"),
    n:      int = Query(default=10, ge=1, le=50),
    order:  str = Query(default="desc", regex="^(asc|desc)$"),
) -> JSONResponse:
    """
    Return top N symbols ranked by metric using Redis sorted sets.
    Example: GET /rankings/sentiment_index?n=10 → top 10 most bullish symbols today.
    """
    from feature_store.redis.client.redis_client import get_redis_client
    import datetime

    if date == "today":
        date = datetime.date.today().isoformat()

    client = get_redis_client()
    rankings = client.get_top_symbols(
        metric=metric,
        date=date,
        n=n,
        ascending=(order == "asc"),
    )

    return JSONResponse(content={
        "metric":   metric,
        "date":     date,
        "order":    order,
        "rankings": [{"symbol": s, "score": round(sc, 4)} for s, sc in rankings],
    })


# ── Health endpoint ───────────────────────────────────────────────────────────

@app.get("/health", summary="Feature server health check")
async def health() -> JSONResponse:
    from feature_store.redis.client.redis_client import get_redis_client
    from feature_store.vector.stores.vector_store_client import get_vector_client

    redis_client  = get_redis_client()
    vector_client = get_vector_client()

    redis_ok  = redis_client.ping()
    vector_ok = vector_client.health()

    status = "healthy" if (redis_ok and vector_ok) else "degraded"

    return JSONResponse(
        status_code=200 if redis_ok else 503,
        content={
            "status":       status,
            "redis":        {"healthy": redis_ok, **redis_client.get_memory_stats()},
            "vector_store": {"healthy": vector_ok, **vector_client.collection_stats()},
            "cache_hit_rate": round(redis_client.get_cache_hit_rate(), 4),
        },
    )


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(app, host="0.0.0.0", port=8003, log_level="info")
