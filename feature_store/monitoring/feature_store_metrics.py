"""
monitoring/feature_store_metrics.py

Prometheus metrics for the Feature & Vector Store layer.

Metrics exposed:
  finsight_redis_cache_hit_rate         — Gauge: Redis hit rate [0, 1]
  finsight_redis_memory_used_mb         — Gauge: Redis memory usage
  finsight_redis_evicted_keys_total     — Counter: keys evicted by LRU
  finsight_feature_retrieval_latency_ms — Histogram: end-to-end feature lookup
  finsight_vector_search_latency_ms     — Histogram: vector search latency
  finsight_vector_collection_size       — Gauge: document count per collection
  finsight_materialisation_duration_s   — Histogram: materialisation job duration
  finsight_rag_context_relevance        — Histogram: RAGAS context relevance score
  finsight_feature_cache_hits_total     — Counter: Redis feature hits vs. misses

Scrape target: http://feature-server:8003/metrics (via Prometheus scrape config)
Grafana dashboard panels: see monitoring/grafana/feature_store_dashboard.json
"""
import logging
from prometheus_client import Counter, Gauge, Histogram, start_http_server

logger = logging.getLogger("finsight.feature_metrics")

# ── Redis metrics ─────────────────────────────────────────────────────────────
REDIS_HIT_RATE = Gauge(
    "finsight_redis_cache_hit_rate",
    "Redis keyspace hit rate (hits / (hits + misses))",
)
REDIS_MEMORY_MB = Gauge(
    "finsight_redis_memory_used_mb",
    "Redis used memory in megabytes",
)
REDIS_EVICTED = Gauge(
    "finsight_redis_evicted_keys_total",
    "Total keys evicted by LRU policy since Redis start",
)
REDIS_FRAGMENTATION = Gauge(
    "finsight_redis_memory_fragmentation_ratio",
    "Redis memory fragmentation ratio (>1.5 = needs restart)",
)

# ── Feature retrieval metrics ─────────────────────────────────────────────────
FEATURE_RETRIEVAL_LATENCY = Histogram(
    "finsight_feature_retrieval_latency_ms",
    "End-to-end feature bundle retrieval latency",
    ["symbol", "service", "cache_status"],   # cache_status: hit | miss
    buckets=[1, 2, 5, 10, 20, 50, 100, 200],
)
FEATURE_CACHE_HITS = Counter(
    "finsight_feature_cache_hits_total",
    "Feature bundle cache hits and misses",
    ["service", "status"],   # status: hit | miss
)

# ── Vector store metrics ──────────────────────────────────────────────────────
VECTOR_SEARCH_LATENCY = Histogram(
    "finsight_vector_search_latency_ms",
    "Vector similarity search latency (ANN + rerank)",
    ["collection", "with_rerank"],
    buckets=[10, 25, 50, 100, 200, 500, 1000],
)
VECTOR_COLLECTION_SIZE = Gauge(
    "finsight_vector_collection_size",
    "Number of embedded documents in each collection",
    ["collection"],
)
RERANK_LATENCY = Histogram(
    "finsight_rerank_latency_ms",
    "Cross-encoder reranking latency",
    buckets=[1, 2, 5, 10, 20, 50],
)

# ── RAG quality metrics ───────────────────────────────────────────────────────
RAG_CONTEXT_RELEVANCE = Histogram(
    "finsight_rag_context_relevance",
    "RAGAS context relevance score [0, 1]",
    ["doc_type", "symbol"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
RAG_FAITHFULNESS = Histogram(
    "finsight_rag_answer_faithfulness",
    "RAGAS answer faithfulness score [0, 1]",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

# ── Materialisation metrics ───────────────────────────────────────────────────
MATERIALISATION_DURATION = Histogram(
    "finsight_materialisation_duration_s",
    "Feature materialisation job duration in seconds",
    ["mode"],   # mode: feast_incremental | direct_redis | full
    buckets=[5, 10, 30, 60, 120, 300, 600],
)
MATERIALISATION_SYMBOLS = Gauge(
    "finsight_materialisation_symbols_total",
    "Number of symbols materialised in the last run",
)
MATERIALISATION_ERRORS = Counter(
    "finsight_materialisation_errors_total",
    "Feature materialisation write errors",
    ["mode"],
)

# ── Embedding metrics ─────────────────────────────────────────────────────────
EMBEDDING_BATCH_LATENCY = Histogram(
    "finsight_embedding_batch_latency_ms",
    "Embedding batch processing latency per chunk",
    ["provider"],   # provider: local | openai
    buckets=[1, 5, 10, 25, 50, 100, 250],
)
EMBEDDING_CHUNKS_TOTAL = Counter(
    "finsight_embedding_chunks_total",
    "Total chunks embedded",
    ["doc_type", "provider"],
)


def collect_redis_metrics() -> None:
    """Collect Redis stats and update Prometheus Gauges. Call periodically."""
    try:
        from redis.client.redis_client import get_redis_client
        client = get_redis_client()

        if not client.ping():
            logger.warning("Redis not reachable for metrics collection")
            return

        stats = client.get_memory_stats()
        REDIS_MEMORY_MB.set(stats.get("used_memory_mb", 0))
        REDIS_EVICTED.set(stats.get("evicted_keys", 0))
        REDIS_FRAGMENTATION.set(stats.get("fragmentation", 0))
        REDIS_HIT_RATE.set(client.get_cache_hit_rate())

    except Exception as exc:
        logger.warning("Redis metrics collection failed: %s", exc)


def collect_vector_store_metrics() -> None:
    """Collect vector store collection sizes."""
    try:
        from vector.stores.vector_store_client import get_vector_client
        client = get_vector_client()

        if not client.health():
            logger.warning("Vector store not reachable for metrics collection")
            return

        for collection, count in client.collection_stats().items():
            VECTOR_COLLECTION_SIZE.labels(collection=collection).set(count)

    except Exception as exc:
        logger.warning("Vector store metrics collection failed: %s", exc)


def start_metrics_collector(scrape_interval_s: int = 30) -> None:
    """
    Start a background thread that collects Redis + Chroma metrics every N seconds.
    Metrics are exposed on the FastAPI /metrics endpoint via prometheus-fastapi-instrumentator.
    """
    import threading, time

    def _collect_loop():
        while True:
            collect_redis_metrics()
            collect_vector_store_metrics()
            time.sleep(scrape_interval_s)

    thread = threading.Thread(target=_collect_loop, daemon=True)
    thread.start()
    logger.info("Feature store metrics collector started (interval=%ds)", scrape_interval_s)
