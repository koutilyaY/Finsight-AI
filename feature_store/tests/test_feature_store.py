"""
tests/test_feature_store.py

Unit tests for the feature store layer.

Tests cover:
  1. RedisClient — feature operations, bundle reads/writes, cache operations
  2. EmbeddingPipeline — chunking logic, deduplication
  3. RAGRetriever — context assembly, RAGAS scoring
  4. VectorStoreClient — search result formatting

All Redis tests use fakeredis (no real Redis needed).
All vector store tests use mocked backends.

Run:
    pip install fakeredis pytest pytest-asyncio
    pytest tests/test_feature_store.py -v
"""
import json
import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ── Redis client tests ────────────────────────────────────────────────────────

class TestFinSightRedisClient:
    """Tests using fakeredis — no real Redis connection needed."""

    @pytest.fixture
    def redis_client(self):
        """Create a client backed by fakeredis for isolation."""
        import fakeredis
        from redis.client.redis_client import FinSightRedisClient

        client = FinSightRedisClient.__new__(FinSightRedisClient)
        client._redis = fakeredis.FakeRedis(decode_responses=False)
        return client

    def test_set_and_get_feature(self, redis_client):
        """Basic set/get round-trip."""
        ok = redis_client.set_feature("AAPL", "sentiment_index", 0.72, ttl=3600)
        assert ok is True

        value = redis_client.get_feature("AAPL", "sentiment_index")
        assert abs(value - 0.72) < 0.0001

    def test_get_feature_returns_default_on_miss(self, redis_client):
        """Cache miss should return default, not raise."""
        value = redis_client.get_feature("NVDA", "nonexistent_feature", default=-1.0)
        assert value == -1.0

    def test_get_feature_none_default_on_miss(self, redis_client):
        result = redis_client.get_feature("NVDA", "nonexistent_feature")
        assert result is None

    def test_set_feature_all_types(self, redis_client):
        """All JSON-serialisable types should round-trip correctly."""
        for value in [0.72, 42, "positive", True, False, None]:
            redis_client.set_feature("AAPL", f"test_{type(value).__name__}", value)
            result = redis_client.get_feature("AAPL", f"test_{type(value).__name__}")
            assert result == value

    def test_set_feature_bundle_and_get(self, redis_client):
        """Bundle write + read should return all fields."""
        features = {
            "sentiment_index":    0.65,
            "total_articles":     42,
            "positive_count":     28,
            "negative_count":     8,
            "day_return_pct":     1.23,
            "is_anomaly":         False,
        }
        ok = redis_client.set_feature_bundle(
            symbol="MSFT",
            service_name="test_service",
            features=features,
            ttl=3600,
        )
        assert ok is True

        result = redis_client.get_feature_bundle("MSFT", "test_service")
        assert result is not None
        assert abs(result["sentiment_index"] - 0.65) < 0.0001
        assert result["total_articles"] == 42
        assert result["is_anomaly"] is False

    def test_get_feature_bundle_returns_none_on_miss(self, redis_client):
        result = redis_client.get_feature_bundle("UNKNOWN", "test_service")
        assert result is None

    def test_batch_bundle_read(self, redis_client):
        """Batch read should return hits and None for misses."""
        features_aapl = {"sentiment_index": 0.8, "total_articles": 50}
        features_msft = {"sentiment_index": 0.3, "total_articles": 30}

        redis_client.set_feature_bundle("AAPL", "test_svc", features_aapl)
        redis_client.set_feature_bundle("MSFT", "test_svc", features_msft)

        results = redis_client.get_feature_bundles_batch(
            symbols=["AAPL", "MSFT", "NVDA"],   # NVDA not set
            service_name="test_svc",
        )

        assert results["AAPL"]["sentiment_index"] == pytest.approx(0.8, abs=0.001)
        assert results["MSFT"]["sentiment_index"] == pytest.approx(0.3, abs=0.001)
        assert results["NVDA"] is None

    def test_inference_cache_hit_and_miss(self, redis_client):
        """Inference cache should return None on miss, cached result on hit."""
        request = {"symbol": "AAPL", "query": "earnings outlook"}
        result  = {"label": "positive", "score": 0.87, "reasoning": "Strong Q4"}

        # Miss
        cached = redis_client.get_cached_inference("finbert", request)
        assert cached is None

        # Write + hit
        redis_client.cache_inference("finbert", request, result, ttl=600)
        cached = redis_client.get_cached_inference("finbert", request)
        assert cached == result

    def test_inference_cache_different_requests_dont_collide(self, redis_client):
        """Different requests should produce different cache keys."""
        req1 = {"symbol": "AAPL", "query": "earnings"}
        req2 = {"symbol": "MSFT", "query": "earnings"}

        redis_client.cache_inference("model", req1, {"result": "aapl"})
        redis_client.cache_inference("model", req2, {"result": "msft"})

        assert redis_client.get_cached_inference("model", req1)["result"] == "aapl"
        assert redis_client.get_cached_inference("model", req2)["result"] == "msft"

    def test_key_prefix_includes_environment(self, redis_client):
        """Keys should be namespaced to prevent cross-environment collisions."""
        redis_client.set_feature("AAPL", "test_feature", 1.0)
        key = redis_client._feature_key("AAPL", "test_feature")
        assert "finsight:" in key
        assert "AAPL" in key
        assert "test_feature" in key

    def test_ping_returns_true_when_connected(self, redis_client):
        assert redis_client.ping() is True


# ── Chunking tests ────────────────────────────────────────────────────────────

class TestTextChunking:
    """Pure logic tests — no I/O."""

    def test_short_text_returns_single_chunk(self):
        from vector.embeddings.embedding_pipeline import chunk_text
        text = "Apple reported strong Q4 earnings."
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_empty_text_returns_empty_list(self):
        from vector.embeddings.embedding_pipeline import chunk_text
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_long_text_splits_into_multiple_chunks(self):
        from vector.embeddings.embedding_pipeline import chunk_text
        # 5000 chars ~ 1250 tokens, should split into ~3 chunks at 512 tokens
        text = "Apple Inc reported record revenue. " * 150  # ~5250 chars
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        assert len(chunks) >= 2

    def test_chunks_have_overlap(self):
        from vector.embeddings.embedding_pipeline import chunk_text
        # Build a text where overlap is detectable
        sentence = "The quick brown fox jumps over the lazy dog. "
        text = sentence * 100  # ~4500 chars
        chunks = chunk_text(text, chunk_size=256, overlap=64)

        if len(chunks) >= 2:
            # Last ~256 chars of chunk 0 should appear at start of chunk 1
            end_of_chunk0   = chunks[0][-256:]
            start_of_chunk1 = chunks[1][:256]
            # There should be some shared content
            assert len(set(end_of_chunk0.split()) & set(start_of_chunk1.split())) > 0

    def test_chunk_id_is_deterministic(self):
        from vector.embeddings.embedding_pipeline import make_chunk_id
        id1 = make_chunk_id("doc-123", 0)
        id2 = make_chunk_id("doc-123", 0)
        assert id1 == id2
        assert len(id1) == 20

    def test_different_chunks_have_different_ids(self):
        from vector.embeddings.embedding_pipeline import make_chunk_id
        assert make_chunk_id("doc-123", 0) != make_chunk_id("doc-123", 1)
        assert make_chunk_id("doc-123", 0) != make_chunk_id("doc-456", 0)


# ── RAGAS scoring tests ───────────────────────────────────────────────────────

class TestRAGASTracker:
    """Test RAGAS metric computation."""

    @pytest.fixture
    def tracker(self):
        from vector.retrieval.rag_retriever import RAGASTracker
        return RAGASTracker()

    def test_context_relevance_perfect_scores(self, tracker):
        from vector.stores.vector_store_client import SearchResult
        chunks = [
            SearchResult("c1", "d1", "news", "AAPL", "text", score=0.9),
            SearchResult("c2", "d2", "news", "AAPL", "text", score=0.8),
        ]
        score = tracker.score_context_relevance("query", chunks)
        assert abs(score - 0.85) < 0.001

    def test_context_relevance_empty_chunks(self, tracker):
        score = tracker.score_context_relevance("query", [])
        assert score == 0.0

    def test_faithfulness_high_overlap(self, tracker):
        context = "Apple reported record revenue of 100 billion dollars in Q4."
        answer  = "Apple reported record revenue in Q4."
        score = tracker.score_answer_faithfulness(answer, context)
        assert score > 0.5

    def test_faithfulness_no_overlap(self, tracker):
        context = "Apple reported revenue in Q4."
        answer  = "Tesla delivered 500000 vehicles in the quarter."
        score = tracker.score_answer_faithfulness(answer, context)
        assert score < 0.5

    def test_faithfulness_empty_inputs(self, tracker):
        score = tracker.score_answer_faithfulness("", "")
        assert score == 0.5   # Neutral on empty


# ── Context assembly tests ────────────────────────────────────────────────────

class TestContextAssembly:
    """Test RAG context formatting for LLM injection."""

    def test_context_includes_source_header(self):
        from vector.retrieval.rag_retriever import assemble_context
        from vector.stores.vector_store_client import SearchResult

        chunks = [SearchResult(
            chunk_id="c1", doc_id="d1", doc_type="news", symbol="AAPL",
            chunk_text="Apple beat earnings estimates this quarter.",
            score=0.85, title="Apple Q4 Results", source="Reuters",
            published_at="2024-01-15",
        )]
        context = assemble_context(chunks, query="AAPL earnings")

        assert "Reuters" in context
        assert "AAPL" in context
        assert "0.85" in context
        assert "Apple beat earnings" in context

    def test_context_deduplicates_same_doc(self):
        """Two chunks from same doc_id should produce one source section."""
        from vector.retrieval.rag_retriever import assemble_context
        from vector.stores.vector_store_client import SearchResult

        chunk1 = SearchResult("c1", "doc-1", "news", "AAPL",
                              "First chunk from article.", 0.9)
        chunk2 = SearchResult("c2", "doc-1", "news", "AAPL",
                              "Second chunk from same article.", 0.7)

        context = assemble_context([chunk1, chunk2], "AAPL")
        # Should only show the higher-scored chunk (dedup by doc_id)
        assert context.count("=== Source") == 1

    def test_context_respects_max_chars(self):
        """Context should not exceed max_chars."""
        from vector.retrieval.rag_retriever import assemble_context
        from vector.stores.vector_store_client import SearchResult

        chunks = [
            SearchResult(f"c{i}", f"doc-{i}", "news", "AAPL",
                         "x" * 2000, 0.9 - i * 0.1)
            for i in range(10)
        ]
        context = assemble_context(chunks, "query", max_chars=3000)
        assert len(context) <= 3500   # Allow slight overflow for header

    def test_empty_chunks_return_no_context_message(self):
        from vector.retrieval.rag_retriever import assemble_context
        context = assemble_context([], "query")
        assert "No relevant context" in context
