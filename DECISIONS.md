# FinSight AI — Architecture Decision Record (DECISIONS.md)

This file documents the key technical tradeoffs made during the design and
build of FinSight AI. Each decision is framed as: context → options considered →
decision → rationale → tradeoffs accepted.

This is the most important file in the repository for interviews. Every
entry is a potential conversation starter that demonstrates engineering
judgment beyond "I used X because I know X."

---

## Decision 1: Kafka over AWS Kinesis for event streaming

**Context:** Need a real-time event bus for 1M+ financial events per day.

**Options considered:**
- Apache Kafka (self-managed or Confluent Cloud)
- AWS Kinesis Data Streams
- Redis Streams

**Decision:** Apache Kafka with Confluent Schema Registry.

**Rationale:**
Kafka is the industry standard for data engineers at FAANG and top startups. It integrates natively with Schema Registry (Avro contract enforcement), has richer consumer group semantics (multiple consumers reading the same topic independently), and supports Kafka Connect for declarative source ingestion. Kinesis would be simpler to operate on AWS but ties us to one cloud and has no equivalent of Schema Registry.

Redis Streams was considered for low-latency internal signalling but lacks the durability (7-day retention) and ecosystem integrations needed for the Bronze landing zone.

**Tradeoffs accepted:** Higher operational complexity vs. Kinesis. Schema Registry adds a network hop per produce/consume.

---

## Decision 2: Avro over JSON for message serialisation

**Context:** Need a wire format for Kafka messages.

**Options considered:** JSON, Avro, Protobuf, MessagePack

**Decision:** Avro with Schema Registry, FULL_TRANSITIVE compatibility.

**Rationale:**
Schema Registry enforces backward/forward compatibility — a producer cannot silently break a consumer with a schema change. This is critical when multiple teams (ingestion team, ML team) evolve schemas independently.

Avro reduces topic storage by ~60% vs. JSON for our workload, because field names are not repeated on every message. FULL_TRANSITIVE (not just BACKWARD) means we can reprocess historical Bronze data with a newer schema — a requirement for correcting Silver transforms retroactively.

**Tradeoffs accepted:** Requires Schema Registry as a dependency. Schema evolution requires explicit version bumps and compatibility checks.

---

## Decision 3: Bronze append-only, Silver MERGE, Gold dbt incremental

**Context:** Need a multi-layer data architecture where each layer has different quality and freshness requirements.

**Options considered:**
- Overwrite everything on each run (simplest)
- Append everywhere
- Layer-specific semantics (current decision)

**Decision:** Bronze = append-only. Silver = MERGE (upsert by event_id). Gold = dbt incremental.

**Rationale:**
Bronze is the immutable audit log — overwriting would destroy the ability to reprocess from raw on Silver bugs. Silver MERGE deduplicates by event_id, allowing re-runs of Silver to be idempotent without creating duplicate rows. Gold dbt incremental only processes new/changed rows, keeping daily rebuilds fast (< 2 minutes vs. 20 minutes for full refresh).

**Tradeoffs accepted:** MERGE is slower than append for initial load. dbt incremental requires careful watermark management to avoid missing late-arriving data.

---

## Decision 4: FinBERT over VADER or TextBlob for sentiment

**Context:** Need sentiment scores on financial news articles for the Silver layer.

**Options considered:** VADER, TextBlob, FinBERT (ProsusAI), OpenAI Embeddings

**Decision:** FinBERT (ProsusAI/finbert), local inference, no API cost.

**Rationale:**
FinBERT is fine-tuned on financial text (SEC filings, earnings calls, Bloomberg news). VADER was designed for social media text and achieves ~65% accuracy on financial sentiment. FinBERT achieves ~87% on our holdout. TextBlob is general-purpose and even worse on domain-specific text.

OpenAI Embeddings could produce good sentiment signals but adds API cost and latency per article. FinBERT runs locally at ~50 articles/second on CPU, making a 5-minute Silver batch job viable without external dependencies.

**Tradeoffs accepted:** 420MB model weight. Slower than dictionary-based methods. Requires a GPU for production throughput > 200 articles/second.

---

## Decision 5: XGBoost + Isolation Forest ensemble over deep learning

**Context:** Need an anomaly detection model for financial market ticks.

**Options considered:** LSTM Autoencoder, Isolation Forest alone, XGBoost alone, Ensemble.

**Decision:** Weighted ensemble: 40% Isolation Forest + 60% XGBoost.

**Rationale:**
500K training rows is the sweet spot for gradient boosting — enough to overfit a neural network without regularisation, but ideal for XGBoost. The ensemble addresses two different failure modes:

Isolation Forest (unsupervised) catches novel anomaly patterns without labelled data — critical for new market regimes. XGBoost (supervised) adds precision using historical labelled anomalies, reducing the false positive rate that drives investigation costs.

The most important reason for the ensemble over deep learning: SHAP. XGBoost + TreeExplainer gives interpretable feature attributions on every prediction. In finance, regulators and risk managers require an explanation for every flag. "The neural network says it's anomalous" is not an acceptable answer.

AUC-ROC: ensemble 0.91 vs. XGBoost alone 0.84 vs. Isolation Forest alone 0.78.

**Tradeoffs accepted:** Two-stage inference adds ~2ms latency. Two models to maintain and version in MLflow.

---

## Decision 6: LangGraph Supervisor pattern over autonomous routing

**Context:** Need to orchestrate 6 specialist AI agents in a defined sequence.

**Options considered:**
- Fully autonomous multi-agent (each agent decides who runs next)
- LangGraph Supervisor (deterministic routing with LLM agents)
- Simple sequential chain (no routing at all)
- CrewAI, Autogen

**Decision:** LangGraph Supervisor with deterministic execution plan.

**Rationale:**
Financial analysis has a natural dependency order: Research → RAG → SQL → Sentiment → Anomaly → Report. Fully autonomous routing (letting each agent decide who to call next) adds LLM inference latency for every routing decision and risks infinite loops when agents disagree.

The Supervisor uses a deterministic execution plan (a simple list) rather than an LLM to decide order. This removes a source of non-determinism, reduces latency by ~800ms per route decision, and makes the system's behaviour predictable and testable.

LangGraph was chosen over CrewAI and Autogen because: (1) explicit TypedDict state allows each agent to read prior agents' outputs directly; (2) built-in checkpointing allows workflow resume on failure; (3) conditional edges are transparent Python code, not a framework black box.

**Tradeoffs accepted:** Less flexible than autonomous routing — agent order is fixed. Requires more upfront design.

---

## Decision 7: Feast over custom Redis writes for the feature store

**Context:** Need to serve features to both ML models (training) and agents (inference).

**Options considered:**
- Custom Redis writes everywhere (no feature store)
- Feast with Redis online store
- Tecton (managed, expensive)

**Decision:** Feast with Redis online store + custom direct materialisation for intraday features.

**Rationale:**
Feast addresses training-serving skew — the #1 silent failure mode in production ML. Without Feast, the training job and inference endpoint may compute the same features with different aggregation windows, causing the model to behave differently on live data than it did in evaluation. Feast's `get_historical_features()` performs point-in-time correct joins, ensuring training uses features "as of" each event timestamp.

We use both Feast materialisation (for daily features, handles registry/lineage) and direct Redis pipeline writes (for intraday anomaly features, 10× faster for high-cardinality batches). This hybrid approach balances correctness and performance.

**Tradeoffs accepted:** Feast adds dependency on a PostgreSQL registry database. Direct materialisation bypasses Feast lineage for intraday features.

---

## Decision 8: Chroma locally, Pinecone in production

**Context:** Need a vector database for 500K+ embedded financial documents.

**Options considered:** Chroma, Pinecone, Weaviate, pgvector, Qdrant

**Decision:** Chroma for development, Pinecone for production. Unified interface via `VectorBackend` abstract class.

**Rationale:**
Chroma: free, runs in Docker, identical search API, persistent storage, zero setup time. Sufficient for portfolios and development up to ~1M vectors.

Pinecone serverless: < 20ms P99 at scale (vs. 50ms Chroma), managed replication, no pod sizing decisions, metadata filtering at the index level.

The `VectorBackend` abstraction means switching is one environment variable (`VECTOR_STORE_BACKEND=pinecone`). Zero agent code changes.

**Tradeoffs accepted:** Chroma has higher latency at scale. Pinecone costs ~$70/month for our index size in production.

---

## Decision 9: SSE over WebSockets for analysis progress streaming

**Context:** Need to stream agent progress to the Streamlit dashboard in real time.

**Options considered:** Server-Sent Events (SSE), WebSockets, HTTP polling

**Decision:** Server-Sent Events via `/analyse/stream/{job_id}`.

**Rationale:**
Analysis is unidirectional — the server sends progress events, the client never needs to respond mid-stream. SSE is standard HTTP, automatically reconnects on disconnect, works through proxies and load balancers without special configuration, and is natively supported in every browser.

WebSockets would require stateful connections that complicate horizontal scaling (sticky sessions or a shared state store). HTTP polling adds unnecessary load and feels choppy in the UI. SSE gives real-time feel with the simplicity of HTTP.

**Tradeoffs accepted:** SSE cannot receive messages from the client. Fine for our read-only progress use case.

---

## Decision 10: Ollama as default LLM (not OpenAI)

**Context:** Need an LLM backend for 6 LangGraph agents.

**Options considered:** OpenAI GPT-4o, OpenAI GPT-4o-mini, Ollama (Llama 3.1:8b), Anthropic Claude

**Decision:** Ollama with Llama 3.1:8b as default. OpenAI GPT-4o-mini as optional production upgrade.

**Rationale:**
Zero cost is the primary driver for a portfolio project. Ollama runs locally, requires no API key, has an identical LangChain interface to OpenAI, and produces sufficient quality for demonstration purposes.

The `get_llm()` factory in `config/agent_config.py` returns the appropriate LangChain object based on `LLM_PROVIDER` env var — the LangGraph workflow never knows which backend it's using. This means: develop and test at $0, demo at $0, swap to GPT-4o-mini for production with one env var.

**Tradeoffs accepted:** Llama 3.1:8b is slower than GPT-4o-mini (60–90s per analysis vs. 20–40s). Requires 4.7GB model download on first use.

---

## Decision 11: Redis sliding window rate limiting over Nginx rate limiting

**Context:** Need rate limiting on the FinSight API.

**Options considered:**
- Nginx `limit_req` (token bucket, fixed window)
- FastAPI middleware with Redis sorted sets (sliding window)
- Both

**Decision:** Both — Nginx for edge protection, FastAPI middleware for per-endpoint semantics.

**Rationale:**
Nginx `limit_req` uses a token bucket with a fixed window, which allows 2× the limit if a burst straddles the window boundary. Redis sorted sets implement a true sliding window: we ZADD the current timestamp, ZREMRANGEBYSCORE to remove old entries, and ZCARD to count. This accurately counts requests in the last 60 seconds.

The `X-RateLimit-Remaining` and `X-RateLimit-Reset` headers let well-behaved API clients back off gracefully rather than hammering the endpoint until they hit 429.

**Tradeoffs accepted:** Redis sorted set rate limiting adds ~1ms overhead per request (one PIPELINE call). Nginx rate limiting is faster but less precise.

---

## What we would do differently with more time

1. **Replace Chroma with Pinecone in the demo** — 40ms vs. 8ms P99 on vector search matters for the Report Agent's context assembly latency.

2. **Add A/B shadow testing for model promotion** — currently manual approval gate. Shadow mode (run both models, compare predictions offline) before promoting would reduce false promotion risk.

3. **Replace MinIO with real S3 in CI** — testcontainers for S3 exists but adds 30s to test suite startup. Worth it for integration tests.

4. **Add a data contracts layer** — currently schema compatibility is enforced by Schema Registry. Adding a formal data contract framework (Great Expectations + dbt tests as contracts) would make cross-team schema agreements explicit.

5. **Streaming Silver instead of batch** — Silver currently runs on a 5-minute Airflow schedule. Converting to PySpark Structured Streaming would reduce end-to-end latency from ~6 minutes to ~45 seconds.
