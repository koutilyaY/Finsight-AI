# FinSight AI — Feature & Vector Store Layer

Online feature serving (Redis), offline feature retrieval (Feast + Spark),
and semantic search (Chroma / Pinecone) for the AI agent layer.

## Architecture

```
Gold Delta (S3/MinIO)
       │
       ├──▶ Feast materialise ──▶ Redis (online, < 10ms)
       │                              │
       │                              ├──▶ Feature bundles  (HGETALL)
       │                              ├──▶ Inference cache  (GET/SET)
       │                              └──▶ Symbol rankings  (ZADD/ZRANGE)
       │
Silver Delta (S3/MinIO)
       │
       └──▶ EmbeddingPipeline ──▶ Chroma/Pinecone (vector, < 200ms)
                                       │
                                       └──▶ RAGRetriever ──▶ LangGraph agents
```

## Services

| Service | Port | Purpose |
|---|---|---|
| Redis Stack | 6379 | Online features + inference cache + rankings |
| Redis Insight | 5540 | GUI for Redis key inspection |
| Feast DB (PG) | 5433 | Feature registry (definitions + lineage) |
| Chroma | 8002 | Local vector DB (dev; Pinecone in prod) |
| Feature Server | 8003 | FastAPI serving all features + vector search |

## Quick start

```bash
cd feature_store
docker-compose up -d

# Install dependencies
pip install -r requirements.txt

# Register Feast feature definitions
cd feast && feast apply

# Run materialisation (populates Redis from Gold tables)
python pipelines/materialise_features.py --mode intraday

# Index documents into vector store
python vector/embeddings/embedding_pipeline.py  # loads Silver → Chroma

# Start the Feature Serving API
uvicorn registry.feature_serving_api:app --host 0.0.0.0 --port 8003

# Explore the API
open http://localhost:8003/docs
```

## API endpoints

```
GET  /features/{symbol}           → Feature bundle from Redis (~5ms)
POST /features/batch              → N symbols in one pipeline call (~15ms)
POST /features/historical         → Point-in-time correct training data (Feast)
POST /vector/search               → Semantic RAG search (~150ms)
GET  /rankings/sentiment_index    → Top 10 most bullish symbols today
GET  /health                      → Redis + Chroma health + collection stats
```

## Key design decisions

**Why Feast over custom Redis writes everywhere?**
Feast tracks feature lineage (which Gold table version produced these features?),
handles point-in-time correct historical feature retrieval for ML training, and
enforces feature contracts between the data layer and the ML layer. Without Feast,
training-serving skew is inevitable as the pipeline evolves.

**Why Redis Hash over Redis String per feature?**
A Hash stores the full feature bundle with one HGETALL call (one round-trip).
Storing features as individual Strings requires N GET calls for N features (N round-trips).
For 14 features per bundle, Hash is 14× fewer round-trips → 14× lower latency.

**Why Chroma in dev, Pinecone in prod?**
Chroma is free, runs in Docker, has no API key, and supports the same search API.
Pinecone serverless has lower latency at scale (< 20ms vs. 50ms for large indexes),
a managed index with automatic replication, and better filtering on metadata.
The VectorBackend abstraction means swapping is one env var change.

**Why cross-encoder re-ranking after ANN search?**
Bi-encoder (ANN) = fast but approximate. Cross-encoder = slow but accurate.
We use ANN to retrieve 20 candidates (recall-optimised), then cross-encoder to
re-rank to top 5 (precision-optimised). Total latency: ~150ms vs. 5ms for ANN alone.
The quality improvement is worth the latency for a system where the LLM is 500ms anyway.

**Why 512-token chunks with 64-token overlap?**
512 tokens is the max context for most embedding models (all-mpnet-base-v2).
64-token overlap preserves sentence context across chunk boundaries — prevents
retrieval misses for queries that span two chunks (common in earnings call analysis).

## Running tests

```bash
pytest tests/test_feature_store.py -v    # 20 unit tests, ~5 seconds, no Docker needed
```

## File structure

```
feature_store/
├── feast/
│   ├── feature_store.yaml           ← Feast project config (offline/online/registry)
│   ├── entities.py                  ← symbol, cik, event_id entity definitions
│   ├── data_sources.py              ← Delta Lake + Kafka source configs
│   ├── feature_views/
│   │   └── sentiment_features.py   ← FeatureView definitions (14 features, 2 views)
│   └── feature_services/
│       └── model_services.py       ← FeatureService bundles per model/agent
├── redis/
│   └── client/
│       └── redis_client.py         ← Connection pool, bundles, cache, rankings
├── vector/
│   ├── embeddings/
│   │   └── embedding_pipeline.py  ← Chunking, batch embedding, document loaders
│   ├── stores/
│   │   └── vector_store_client.py ← Chroma + Pinecone backends (Strategy pattern)
│   └── retrieval/
│       └── rag_retriever.py       ← ANN → rerank → context assembly → RAGAS eval
├── pipelines/
│   └── materialise_features.py    ← Gold → Redis materialisation (Feast + direct)
├── registry/
│   └── feature_serving_api.py     ← FastAPI: /features, /vector/search, /rankings
├── monitoring/
│   └── feature_store_metrics.py   ← Prometheus: Redis, Chroma, RAGAS metrics
└── tests/
    └── test_feature_store.py      ← 20 unit tests (fakeredis, no Docker needed)
```
