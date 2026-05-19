"""
vector/stores/vector_store_client.py

Unified vector store client with swappable backends.

Dev backend:   Chroma (local Docker, free, persistent)
Prod backend:  Pinecone (managed, serverless, scales to 500M+ vectors)

The VectorStoreClient interface is identical for both — swap backends
via VECTOR_STORE_BACKEND env var without changing any agent code.

Collections (Chroma) / Indexes (Pinecone):
  finsight_news           — News article chunks (768-dim, daily refresh)
  finsight_sec_filings    — SEC filing chunks (768-dim, weekly refresh)
  finsight_earnings       — Earnings transcript chunks (768-dim, quarterly)
  finsight_reports        — Generated analyst reports (768-dim, daily)

Metadata filter patterns (critical for precision):
  {"symbol": "AAPL"}                    — AAPL-only results
  {"doc_type": "sec_filing"}            — Regulatory docs only
  {"symbol": "AAPL", "doc_type": "news"} — AAPL news only

Interview talking point:
  "I built a backend-agnostic interface because we started with Chroma locally
   (zero cost, instant setup) and planned to move to Pinecone in production.
   The interface abstraction meant the LangGraph agent code never changed —
   only the env var. In the interview, I can point to the ChromaBackend and
   PineconeBackend classes as a concrete example of the Strategy pattern."
"""
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("finsight.vector_store")

VECTOR_STORE_BACKEND = os.environ.get("VECTOR_STORE_BACKEND", "chroma")
CHROMA_HOST          = os.environ.get("CHROMA_HOST",          "localhost")
CHROMA_PORT          = int(os.environ.get("CHROMA_PORT",      "8002"))
PINECONE_API_KEY     = os.environ.get("PINECONE_API_KEY",     "")
PINECONE_ENVIRONMENT = os.environ.get("PINECONE_ENVIRONMENT", "us-east1-gcp")
EMBEDDING_DIM        = 768

COLLECTION_NAMES = {
    "news":       "finsight_news",
    "sec_filing": "finsight_sec_filings",
    "earnings":   "finsight_earnings",
    "report":     "finsight_reports",
}


@dataclass
class SearchResult:
    """One result from a similarity search."""
    chunk_id:    str
    doc_id:      str
    doc_type:    str
    symbol:      str
    chunk_text:  str
    score:       float        # Cosine similarity [0, 1]
    title:       str = ""
    source:      str = ""
    published_at: str = ""
    metadata:    dict = None

    def __post_init__(self):
        self.metadata = self.metadata or {}


# ── Abstract backend ──────────────────────────────────────────────────────────

class VectorBackend(ABC):
    @abstractmethod
    def upsert(self, collection: str, chunks: list) -> int: ...

    @abstractmethod
    def search(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int,
        filters: Optional[dict],
    ) -> list[SearchResult]: ...

    @abstractmethod
    def delete(self, collection: str, doc_ids: list[str]) -> int: ...

    @abstractmethod
    def count(self, collection: str) -> int: ...

    @abstractmethod
    def health(self) -> bool: ...


# ── Chroma backend (dev) ─────────────────────────────────────────────────────

class ChromaBackend(VectorBackend):
    """
    Chroma vector DB backend.
    Persistent storage in Docker volume — survives container restarts.
    Collections are created automatically on first upsert.
    """

    def __init__(self) -> None:
        import chromadb
        self._client = chromadb.HttpClient(
            host=CHROMA_HOST,
            port=CHROMA_PORT,
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        logger.info("Chroma backend connected: %s:%d", CHROMA_HOST, CHROMA_PORT)

    def _get_or_create_collection(self, collection: str):
        """Get a collection, creating it if it doesn't exist."""
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        return self._client.get_or_create_collection(
            name=collection,
            metadata={
                "hnsw:space": "cosine",       # Cosine similarity
                "hnsw:construction_ef": 200,   # Higher = better recall, slower build
                "hnsw:M": 16,                  # Number of connections per node
            },
        )

    def upsert(self, collection: str, chunks: list) -> int:
        """
        Upsert EmbeddedChunk objects into Chroma.
        Uses chunk_id as the Chroma ID — idempotent on re-run.
        """
        if not chunks:
            return 0

        coll = self._get_or_create_collection(collection)

        ids         = [c.chunk_id for c in chunks]
        embeddings  = [c.embedding for c in chunks]
        documents   = [c.chunk_text for c in chunks]
        metadatas   = [
            {
                "doc_id":      c.doc_id,
                "doc_type":    c.doc_type,
                "symbol":      c.symbol,
                "chunk_index": c.chunk_index,
                "title":       c.title[:200],
                "source":      c.source[:100],
                "published_at":c.published_at,
                **{k: str(v) for k, v in (c.metadata or {}).items()},
            }
            for c in chunks
        ]

        # Chroma upsert in batches of 500 (Chroma recommends < 1000 per call)
        batch_size = 500
        for i in range(0, len(chunks), batch_size):
            coll.upsert(
                ids=        ids[i:i+batch_size],
                embeddings= embeddings[i:i+batch_size],
                documents=  documents[i:i+batch_size],
                metadatas=  metadatas[i:i+batch_size],
            )

        logger.info("Chroma upsert: collection=%s count=%d", collection, len(chunks))
        return len(chunks)

    def search(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: Optional[dict] = None,
    ) -> list[SearchResult]:
        """
        Cosine similarity search with optional metadata filters.

        Filters use Chroma's where clause syntax:
          {"symbol": "AAPL"}                   → exact match
          {"$and": [{"symbol":"AAPL"},{"doc_type":"news"}]}  → AND
        """
        try:
            coll = self._get_or_create_collection(collection)
            where = filters if filters else None

            t0 = time.monotonic()
            results = coll.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self.count(collection) or top_k),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            latency_ms = (time.monotonic() - t0) * 1000

            logger.debug(
                "Chroma search: collection=%s top_k=%d latency_ms=%.1f",
                collection, top_k, latency_ms
            )

            search_results = []
            if not results["ids"] or not results["ids"][0]:
                return []

            for doc_id, document, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # Chroma returns L2 distance for cosine space — convert to similarity
                similarity = 1 - distance
                search_results.append(SearchResult(
                    chunk_id=    doc_id,
                    doc_id=      metadata.get("doc_id", ""),
                    doc_type=    metadata.get("doc_type", ""),
                    symbol=      metadata.get("symbol", ""),
                    chunk_text=  document,
                    score=       round(similarity, 4),
                    title=       metadata.get("title", ""),
                    source=      metadata.get("source", ""),
                    published_at=metadata.get("published_at", ""),
                    metadata=    metadata,
                ))

            return sorted(search_results, key=lambda r: r.score, reverse=True)

        except Exception as exc:
            logger.error("Chroma search failed: collection=%s error=%s", collection, exc)
            return []

    def delete(self, collection: str, doc_ids: list[str]) -> int:
        """Delete all chunks belonging to a list of doc_ids."""
        coll = self._get_or_create_collection(collection)
        coll.delete(where={"doc_id": {"$in": doc_ids}})
        return len(doc_ids)

    def count(self, collection: str) -> int:
        """Return total vector count in a collection."""
        try:
            return self._client.get_or_create_collection(collection).count()
        except Exception:
            return 0

    def health(self) -> bool:
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False


# ── Pinecone backend (production) ─────────────────────────────────────────────

class PineconeBackend(VectorBackend):
    """
    Pinecone serverless vector DB backend.
    - Serverless: no pod sizing, auto-scales to 500M+ vectors
    - Namespaces: use doc_type as Pinecone namespace for isolation
    - Metadata filters: same API as Chroma (translated internally)

    Setup: Create one index 'finsight' with dimension=768, metric=cosine.
    """

    def __init__(self) -> None:
        from pinecone import Pinecone, ServerlessSpec  # type: ignore
        self._pc = Pinecone(api_key=PINECONE_API_KEY)
        index_name = "finsight"

        # Create index if it doesn't exist
        existing = [i.name for i in self._pc.list_indexes()]
        if index_name not in existing:
            self._pc.create_index(
                name=index_name,
                dimension=EMBEDDING_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            logger.info("Created Pinecone index: %s (dim=%d)", index_name, EMBEDDING_DIM)

        self._index = self._pc.Index(index_name)
        logger.info("Pinecone backend connected: index=finsight")

    def upsert(self, collection: str, chunks: list) -> int:
        """Upsert using collection name as Pinecone namespace."""
        if not chunks:
            return 0

        vectors = []
        for c in chunks:
            vectors.append({
                "id":     c.chunk_id,
                "values": c.embedding,
                "metadata": {
                    "doc_id":      c.doc_id,
                    "doc_type":    c.doc_type,
                    "symbol":      c.symbol,
                    "chunk_index": c.chunk_index,
                    "chunk_text":  c.chunk_text[:1000],   # Pinecone metadata limit
                    "title":       c.title[:200],
                    "source":      c.source[:100],
                    "published_at":c.published_at,
                },
            })

        # Pinecone upsert: batches of 100 (Pinecone limit per call)
        for i in range(0, len(vectors), 100):
            self._index.upsert(vectors=vectors[i:i+100], namespace=collection)

        logger.info("Pinecone upsert: namespace=%s count=%d", collection, len(chunks))
        return len(chunks)

    def search(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: Optional[dict] = None,
    ) -> list[SearchResult]:
        """Cosine search with Pinecone metadata filter syntax."""
        try:
            t0 = time.monotonic()
            response = self._index.query(
                vector=query_embedding,
                top_k=top_k,
                namespace=collection,
                filter=filters,
                include_metadata=True,
            )
            latency_ms = (time.monotonic() - t0) * 1000
            logger.debug("Pinecone search: latency_ms=%.1f", latency_ms)

            results = []
            for match in response.matches:
                meta = match.metadata or {}
                results.append(SearchResult(
                    chunk_id=    match.id,
                    doc_id=      meta.get("doc_id", ""),
                    doc_type=    meta.get("doc_type", ""),
                    symbol=      meta.get("symbol", ""),
                    chunk_text=  meta.get("chunk_text", ""),
                    score=       round(match.score, 4),
                    title=       meta.get("title", ""),
                    source=      meta.get("source", ""),
                    published_at=meta.get("published_at", ""),
                    metadata=    meta,
                ))
            return results

        except Exception as exc:
            logger.error("Pinecone search failed: %s", exc)
            return []

    def delete(self, collection: str, doc_ids: list[str]) -> int:
        self._index.delete(filter={"doc_id": {"$in": doc_ids}}, namespace=collection)
        return len(doc_ids)

    def count(self, collection: str) -> int:
        try:
            stats = self._index.describe_index_stats()
            return stats.namespaces.get(collection, {}).get("vector_count", 0)
        except Exception:
            return 0

    def health(self) -> bool:
        try:
            self._index.describe_index_stats()
            return True
        except Exception:
            return False


# ── Unified client ────────────────────────────────────────────────────────────

class VectorStoreClient:
    """
    Unified vector store interface. Backend is selected via VECTOR_STORE_BACKEND.

    Usage (same code for Chroma and Pinecone):
        client = VectorStoreClient()
        client.upsert_chunks("news", embedded_chunks)
        results = client.search("news", query_embedding, top_k=5, symbol="AAPL")
    """

    def __init__(self) -> None:
        backend = VECTOR_STORE_BACKEND.lower()
        if backend == "pinecone":
            self._backend = PineconeBackend()
        else:
            self._backend = ChromaBackend()

        logger.info("VectorStoreClient initialised: backend=%s", backend)

    def upsert_chunks(self, doc_type: str, chunks: list) -> int:
        """Upsert EmbeddedChunk objects into the appropriate collection."""
        collection = COLLECTION_NAMES.get(doc_type, f"finsight_{doc_type}")
        return self._backend.upsert(collection, chunks)

    def search(
        self,
        doc_type: str,
        query_embedding: list[float],
        top_k: int = 10,
        symbol: Optional[str] = None,
        extra_filters: Optional[dict] = None,
    ) -> list[SearchResult]:
        """
        Semantic similarity search with optional symbol filter.

        Args:
            doc_type:      Collection to search (news | sec_filing | earnings | report)
            query_embedding: Query vector from EmbeddingPipeline.embed_query()
            top_k:         Number of results to return
            symbol:        Filter to this ticker symbol only (None = all symbols)
            extra_filters: Additional metadata filters
        """
        collection = COLLECTION_NAMES.get(doc_type, f"finsight_{doc_type}")

        # Build filter
        filters = {}
        if symbol:
            filters["symbol"] = symbol.upper()
        if extra_filters:
            filters.update(extra_filters)

        return self._backend.search(
            collection=collection,
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters if filters else None,
        )

    def search_all_collections(
        self,
        query_embedding: list[float],
        top_k_per_collection: int = 5,
        symbol: Optional[str] = None,
    ) -> dict[str, list[SearchResult]]:
        """
        Search all four collections and return results grouped by doc_type.
        Used by the RAG Agent to get a comprehensive view across document types.
        """
        results = {}
        for doc_type in COLLECTION_NAMES:
            results[doc_type] = self.search(
                doc_type=doc_type,
                query_embedding=query_embedding,
                top_k=top_k_per_collection,
                symbol=symbol,
            )
        return results

    def collection_stats(self) -> dict[str, int]:
        """Return vector count per collection — shown in monitoring dashboard."""
        return {
            doc_type: self._backend.count(COLLECTION_NAMES[doc_type])
            for doc_type in COLLECTION_NAMES
        }

    def health(self) -> bool:
        return self._backend.health()


# Module-level singleton
_vector_client: Optional[VectorStoreClient] = None

def get_vector_client() -> VectorStoreClient:
    global _vector_client
    if _vector_client is None:
        _vector_client = VectorStoreClient()
    return _vector_client
