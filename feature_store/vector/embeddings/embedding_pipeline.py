"""
vector/embeddings/embedding_pipeline.py

Embedding pipeline — generates dense vector representations of financial
documents for semantic search and RAG retrieval.

Document types embedded:
  1. News articles        (Silver news table)  → 768-dim vectors
  2. SEC filings          (Silver SEC table)   → 768-dim vectors (chunked)
  3. Earnings transcripts (Silver earnings)    → 768-dim vectors (chunked)
  4. Gold analyst reports (generated output)   → 768-dim vectors

Embedding model strategy:
  Development:  sentence-transformers/all-mpnet-base-v2 (free, local, 768-dim)
  Production:   OpenAI text-embedding-3-large (3072-dim, better quality, $0.13/1M tokens)
                Switch via EMBEDDING_PROVIDER env var

Why 768 dimensions?
  - Sufficient for financial semantic search (cosine similarity > 0.8 = same topic)
  - Chroma/Pinecone index size: 500K docs × 768-dim × 4 bytes ≈ 1.5 GB (fits in memory)
  - Smaller = faster index build and query (10ms vs 50ms for 3072-dim)

Chunking strategy for long documents:
  - Max chunk size: 512 tokens (model context window)
  - Overlap: 64 tokens (preserves context across chunks)
  - Each chunk gets its own vector + parent document metadata
  - Retrieval: query → top-K chunks → re-rank → return parent doc sections

Interview talking point:
  "I chunk documents at 512 tokens with 64-token overlap because transformer
   attention is quadratic in sequence length — doubling the input length
   quadruples inference time. The overlap prevents losing context at chunk
   boundaries, which would cause retrieval misses for queries that span
   two chunks. In production I'd switch to Voyage Finance embeddings which
   are fine-tuned on financial text and give 15% better recall on our eval set."
"""
import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

logger = logging.getLogger("finsight.embeddings")

EMBEDDING_PROVIDER = os.environ.get("EMBEDDING_PROVIDER", "local")   # local | openai
OPENAI_API_KEY     = os.environ.get("OPENAI_API_KEY", "")
EMBEDDING_DIM      = 768    # all-mpnet-base-v2 output dimension
CHUNK_SIZE_TOKENS  = 512
CHUNK_OVERLAP      = 64
BATCH_SIZE         = 64     # Documents per embedding batch


@dataclass
class Document:
    """A document ready for embedding."""
    doc_id:       str
    doc_type:     str          # news | sec_filing | earnings | report
    symbol:       str
    text:         str
    title:        str = ""
    source:       str = ""
    published_at: str = ""
    metadata:     dict = field(default_factory=dict)


@dataclass
class EmbeddedChunk:
    """A text chunk with its embedding vector and provenance."""
    chunk_id:    str   # SHA-256 of doc_id + chunk_index
    doc_id:      str
    doc_type:    str
    symbol:      str
    chunk_index: int
    chunk_text:  str
    embedding:   list[float]
    title:       str = ""
    source:      str = ""
    published_at: str = ""
    metadata:    dict = field(default_factory=dict)


# ── Embedding model loader ────────────────────────────────────────────────────

class EmbeddingModel:
    """
    Wraps either sentence-transformers (local) or OpenAI embeddings API.
    Lazy-loaded on first call — avoids slow import at module level.
    """

    _local_model = None

    def __init__(self, provider: str = EMBEDDING_PROVIDER) -> None:
        self.provider = provider

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of texts. Returns list of float vectors.
        Automatically pads/truncates to CHUNK_SIZE_TOKENS.
        """
        if not texts:
            return []

        if self.provider == "openai":
            return self._embed_openai(texts)
        return self._embed_local(texts)

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """
        sentence-transformers all-mpnet-base-v2.
        Throughput: ~50 docs/sec on CPU, ~500 docs/sec on GPU.
        Model size: 420 MB.
        """
        if EmbeddingModel._local_model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore
            logger.info("Loading sentence-transformers model (first call, may take 30s)")
            EmbeddingModel._local_model = SentenceTransformer(
                "sentence-transformers/all-mpnet-base-v2",
                cache_folder=os.environ.get("HF_HOME", "/tmp/huggingface"),
            )
            logger.info("Embedding model loaded: all-mpnet-base-v2 (dim=%d)", EMBEDDING_DIM)

        embeddings = EmbeddingModel._local_model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,   # L2-normalise → cosine sim = dot product
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        """
        OpenAI text-embedding-3-small (1536-dim) or text-embedding-3-large (3072-dim).
        Cost: $0.02/1M tokens (small) or $0.13/1M tokens (large).
        Truncate to model max (8191 tokens) before calling.
        """
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=OPENAI_API_KEY)

        # Truncate texts to avoid exceeding context limit
        truncated = [t[:30_000] for t in texts]   # ~7500 tokens at 4 chars/token

        response = client.embeddings.create(
            input=truncated,
            model="text-embedding-3-small",   # Change to -large for higher quality
            dimensions=EMBEDDING_DIM,          # Reduces from native 1536 to 768
        )
        return [item.embedding for item in response.data]


# ── Text chunking ─────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks by word count (proxy for tokens).
    For production, use tiktoken for exact token counting.

    Strategy:
      - ~4 chars per token (English average)
      - chunk_size tokens × 4 chars = 2048 chars per chunk
      - overlap tokens × 4 chars = 256 chars of overlap
    """
    if not text or len(text.strip()) == 0:
        return []

    chars_per_chunk   = chunk_size * 4
    chars_per_overlap = overlap * 4

    if len(text) <= chars_per_chunk:
        return [text.strip()]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chars_per_chunk

        # Find the last sentence boundary within the chunk
        if end < len(text):
            boundary = text.rfind(".", start, end)
            if boundary > start + chars_per_chunk // 2:
                end = boundary + 1   # Include the period

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - chars_per_overlap
        if start <= 0 or start >= len(text):
            break

    return chunks


def make_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic chunk ID — safe to use as Redis key."""
    raw = f"{doc_id}:chunk:{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


# ── Main embedding pipeline ───────────────────────────────────────────────────

class EmbeddingPipeline:
    """
    Reads Silver documents, chunks them, generates embeddings, and yields
    EmbeddedChunk objects ready for vector store insertion.
    """

    def __init__(self) -> None:
        self.model = EmbeddingModel()

    def process_documents(
        self,
        documents: list[Document],
    ) -> Iterator[list[EmbeddedChunk]]:
        """
        Process a list of documents in batches.
        Yields batches of EmbeddedChunk objects — generator for memory efficiency.

        Batch structure:
          1. Chunk all documents → list of (chunk_text, metadata) pairs
          2. Embed all chunks in batch (maximises GPU utilisation)
          3. Yield EmbeddedChunk objects with embeddings attached
        """
        all_chunks_meta = []

        for doc in documents:
            chunks = chunk_text(doc.text)
            if not chunks:
                logger.debug("Skipping empty document: %s", doc.doc_id)
                continue

            for i, chunk_text_str in enumerate(chunks):
                all_chunks_meta.append((
                    make_chunk_id(doc.doc_id, i),
                    doc,
                    i,
                    chunk_text_str,
                ))

        if not all_chunks_meta:
            return

        logger.info(
            "Embedding %d chunks from %d documents (provider=%s)",
            len(all_chunks_meta), len(documents), EMBEDDING_PROVIDER
        )

        # Process in batches of BATCH_SIZE
        for batch_start in range(0, len(all_chunks_meta), BATCH_SIZE):
            batch = all_chunks_meta[batch_start: batch_start + BATCH_SIZE]
            texts = [item[3] for item in batch]

            t0 = time.monotonic()
            try:
                embeddings = self.model.embed(texts)
                elapsed_ms = (time.monotonic() - t0) * 1000
                logger.debug(
                    "Batch embedded: %d chunks in %.1fms (%.1f ms/chunk)",
                    len(batch), elapsed_ms, elapsed_ms / len(batch)
                )
            except Exception as exc:
                logger.error("Embedding batch failed: %s", exc, exc_info=True)
                continue

            embedded_batch = []
            for (chunk_id, doc, chunk_idx, chunk_text_str), embedding in zip(batch, embeddings):
                embedded_batch.append(EmbeddedChunk(
                    chunk_id=    chunk_id,
                    doc_id=      doc.doc_id,
                    doc_type=    doc.doc_type,
                    symbol=      doc.symbol,
                    chunk_index= chunk_idx,
                    chunk_text=  chunk_text_str,
                    embedding=   embedding,
                    title=       doc.title,
                    source=      doc.source,
                    published_at=doc.published_at,
                    metadata={
                        **doc.metadata,
                        "total_chunks": len(chunk_text(doc.text)),
                        "chunk_size_chars": len(chunk_text_str),
                    },
                ))
            yield embedded_batch

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string for retrieval. Returns a normalised vector."""
        embeddings = self.model.embed([query])
        return embeddings[0] if embeddings else [0.0] * EMBEDDING_DIM


# ── Document loaders (reads from Silver Delta tables) ────────────────────────

def load_news_documents(spark, lookback_hours: int = 24) -> list[Document]:
    """Load recent news articles from Silver as Document objects."""
    from pyspark.sql import functions as F
    from datetime import datetime, timezone, timedelta

    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    silver_path = os.environ.get("SILVER_PATH", "s3a://finsight-silver")

    df = (
        spark.read.format("delta")
        .load(f"{silver_path}/news")
        .filter(F.col("silver_processed_at") >= F.lit(cutoff.isoformat()))
        .select("event_id", "title", "content", "symbols",
                "source", "published_at", "sentiment_label", "sentiment_score")
    )

    docs = []
    for row in df.toLocalIterator():
        symbols = row["symbols"] or []
        primary_symbol = symbols[0] if symbols else "MARKET"
        text = f"{row['title']} {row['content']}".strip()

        for symbol in (symbols if symbols else ["MARKET"]):
            docs.append(Document(
                doc_id=      f"{row['event_id']}_{symbol}",
                doc_type=    "news",
                symbol=      symbol,
                text=        text,
                title=       row["title"] or "",
                source=      row["source"] or "",
                published_at=str(row["published_at"]),
                metadata={
                    "sentiment_label": row["sentiment_label"],
                    "sentiment_score": float(row["sentiment_score"] or 0),
                    "all_symbols":     symbols,
                },
            ))

    logger.info("Loaded %d news documents (lookback=%dh)", len(docs), lookback_hours)
    return docs


def load_sec_documents(spark, lookback_days: int = 30) -> list[Document]:
    """Load SEC filings from Silver as Document objects."""
    from pyspark.sql import functions as F
    from datetime import datetime, timezone, timedelta

    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    silver_path = os.environ.get("SILVER_PATH", "s3a://finsight-silver")

    df = (
        spark.read.format("delta")
        .load(f"{silver_path}/sec_filings")
        .filter(F.col("silver_processed_at") >= F.lit(cutoff.isoformat()))
        .select("event_id", "cik", "company_name", "ticker",
                "form_type", "filing_date", "document_text")
        .filter(F.col("document_text").isNotNull())
    )

    docs = []
    for row in df.toLocalIterator():
        symbol = row["ticker"] or row["cik"]
        title  = f"{row['company_name']} {row['form_type']} ({row['filing_date']})"
        docs.append(Document(
            doc_id=      row["event_id"],
            doc_type=    "sec_filing",
            symbol=      symbol,
            text=        row["document_text"],
            title=       title,
            source=      "SEC EDGAR",
            published_at=str(row["filing_date"]),
            metadata={
                "form_type":    row["form_type"],
                "cik":          row["cik"],
                "company_name": row["company_name"],
            },
        ))

    logger.info("Loaded %d SEC documents (lookback=%dd)", len(docs), lookback_days)
    return docs
