"""
tools/agent_tools.py

LangChain tool definitions for all FinSight agents.

Each tool wraps a capability (feature lookup, SQL query, vector search, web search)
in a @tool decorator so LangGraph agents can select and call them autonomously.

Tool design principles:
  1. Every tool returns a structured string (JSON-like) the LLM can parse
  2. Tools never throw — they return error dicts so agents can recover gracefully
  3. Tool descriptions are precise — the LLM uses them to decide which tool to call
  4. Input schemas use Pydantic for validation before any I/O

Interview talking point:
  "I designed tools to return error dicts rather than raise exceptions because
   a LangGraph agent that catches an exception is stuck — it can't reason about
   what went wrong. When get_symbol_features returns {'error': 'symbol not found',
   'suggestion': 'check materialisation'}, the agent can decide to try a different
   symbol or call the SQL tool as a fallback."
"""
import json
import logging
import os
import time
from typing import Optional

from langchain_core.tools import tool

logger = logging.getLogger("finsight.tools")

FEATURE_API_URL = os.environ.get("FEATURE_API_URL", "http://localhost:8003")


# ── Feature store tools ──────────────────────────────────────────────────────

@tool
def get_symbol_features(symbol: str, service: str = "sentiment_agent_feature_service") -> str:
    """
    Retrieve real-time feature bundle for a stock symbol from Redis.
    Returns sentiment scores, price data, article counts, and anomaly flags.
    Use this first when analysing any specific stock symbol.

    Args:
        symbol: Stock ticker (e.g. AAPL, MSFT, NVDA)
        service: Feature service name (default: sentiment_agent_feature_service)
    """
    import requests
    try:
        resp = requests.get(
            f"{FEATURE_API_URL}/features/{symbol.upper()}",
            params={"service_name": service},
            timeout=5,
        )
        if resp.status_code == 404:
            return json.dumps({
                "error": f"No features found for {symbol.upper()}",
                "suggestion": "Symbol may not be in watchlist or features not materialised",
            })
        resp.raise_for_status()
        return json.dumps(resp.json(), indent=2)
    except requests.RequestException as e:
        return json.dumps({"error": str(e), "symbol": symbol})


@tool
def get_top_ranked_symbols(metric: str = "sentiment_index", n: int = 10) -> str:
    """
    Get the top N symbols ranked by a metric (sentiment_index, day_return_pct).
    Returns a ranked list with scores — use to identify market leaders/laggards.

    Args:
        metric: Ranking metric (sentiment_index | day_return_pct | max_z_score)
        n: Number of symbols to return (1-50)
    """
    import requests
    try:
        resp = requests.get(
            f"{FEATURE_API_URL}/rankings/{metric}",
            params={"n": n, "date": "today", "order": "desc"},
            timeout=5,
        )
        resp.raise_for_status()
        return json.dumps(resp.json(), indent=2)
    except requests.RequestException as e:
        return json.dumps({"error": str(e), "metric": metric})


@tool
def get_batch_features(symbols: list[str]) -> str:
    """
    Retrieve feature bundles for multiple symbols in one call.
    More efficient than calling get_symbol_features N times.
    Use when comparing multiple stocks or building a portfolio view.

    Args:
        symbols: List of stock tickers (e.g. ["AAPL", "MSFT", "GOOGL"])
    """
    import requests
    try:
        resp = requests.post(
            f"{FEATURE_API_URL}/features/batch",
            json={"symbols": [s.upper() for s in symbols],
                  "service_name": "sentiment_agent_feature_service"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        # Summarise to avoid bloating the agent context
        summary = {
            "hits": data["hits"],
            "misses": data["misses"],
            "results": {
                sym: {
                    "sentiment_index": feat.get("sentiment_index"),
                    "total_articles": feat.get("total_articles"),
                    "day_return_pct": feat.get("day_return_pct"),
                    "sentiment_price_divergence": feat.get("sentiment_price_divergence"),
                } if feat else None
                for sym, feat in (data.get("results") or {}).items()
            }
        }
        return json.dumps(summary, indent=2)
    except requests.RequestException as e:
        return json.dumps({"error": str(e)})


# ── Vector search / RAG tool ─────────────────────────────────────────────────

@tool
def search_financial_documents(
    query: str,
    symbol: Optional[str] = None,
    doc_types: Optional[list[str]] = None,
    top_k: int = 5,
) -> str:
    """
    Semantic search over financial documents (news, SEC filings, earnings transcripts).
    Returns the most relevant document chunks as context for answering questions.
    Use when you need factual backing from primary sources.

    Args:
        query: Natural language question (e.g. "Apple revenue guidance Q4 2024")
        symbol: Filter to a specific ticker (optional)
        doc_types: List of doc types: news, sec_filing, earnings (optional, defaults to all)
        top_k: Number of document chunks to retrieve (1-10)
    """
    import requests
    try:
        payload = {
            "query": query,
            "symbol": symbol.upper() if symbol else None,
            "doc_types": doc_types or ["news", "sec_filing", "earnings"],
            "top_k": min(top_k, 10),
            "min_score": 0.3,
        }
        resp = requests.post(
            f"{FEATURE_API_URL}/vector/search",
            json=payload,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

        # Return context text + chunk metadata (not the full JSON)
        result = {
            "context": data.get("context", ""),
            "chunks_found": len(data.get("chunks", [])),
            "sources": [
                {
                    "source": c.get("source"),
                    "title": c.get("title"),
                    "date": c.get("published_at", "")[:10],
                    "relevance": c.get("score"),
                    "doc_type": c.get("doc_type"),
                }
                for c in (data.get("chunks") or [])
            ],
            "retrieval_ms": data.get("retrieval_ms"),
        }
        return json.dumps(result, indent=2)
    except requests.RequestException as e:
        return json.dumps({"error": str(e), "query": query})


# ── SQL / Gold table tool ─────────────────────────────────────────────────────

@tool
def query_gold_table(
    symbol: str,
    metric: str,
    lookback_days: int = 30,
) -> str:
    """
    Query the Gold layer Delta tables for historical financial metrics.
    Returns time-series data for a symbol over the specified lookback period.
    Use for trend analysis, computing moving averages, or spotting patterns.

    Args:
        symbol: Stock ticker
        metric: One of: sentiment_index, day_return_pct, max_z_score,
                sentiment_price_divergence, total_articles, day_volume
        lookback_days: Days of history to return (1-365)
    """
    try:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from config.agent_config import GOLD_PATH

        # Lazy Spark import — only when tool is called
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
        from datetime import datetime, timezone, timedelta

        spark = SparkSession.getActiveSession()
        if spark is None:
            return json.dumps({"error": "No active Spark session — cannot query Gold tables"})

        cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).date().isoformat()

        df = (
            spark.read.format("delta")
            .load(f"{GOLD_PATH}/symbol_sentiment")
            .filter(F.col("symbol") == symbol.upper())
            .filter(F.col("event_date") >= cutoff)
            .select("event_date", "symbol", metric)
            .orderBy("event_date")
        )

        rows = [{"date": str(r["event_date"]), "value": r[metric]} for r in df.collect()]

        return json.dumps({
            "symbol": symbol.upper(),
            "metric": metric,
            "lookback_days": lookback_days,
            "data_points": len(rows),
            "series": rows,
            "summary": {
                "min": min((r["value"] for r in rows if r["value"] is not None), default=None),
                "max": max((r["value"] for r in rows if r["value"] is not None), default=None),
                "latest": rows[-1]["value"] if rows else None,
            }
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e), "symbol": symbol, "metric": metric})


# ── Web search tool ───────────────────────────────────────────────────────────

@tool
def web_search_financial_news(query: str, max_results: int = 5) -> str:
    """
    Search the web for recent financial news and analyst commentary.
    Use for information that may be too recent to be in the document store.
    Returns headlines, summaries, and source URLs.

    Args:
        query: Search query (e.g. "Apple Q4 2024 earnings beat analyst estimates")
        max_results: Number of results to return (1-10)
    """
    try:
        from duckduckgo_search import DDGS  # type: ignore
        results = []
        with DDGS() as ddgs:
            for r in ddgs.news(
                query,
                max_results=min(max_results, 10),
                timelimit="m",   # Last month
            ):
                results.append({
                    "title":   r.get("title", ""),
                    "body":    r.get("body", "")[:500],   # Truncate
                    "source":  r.get("source", ""),
                    "url":     r.get("url", ""),
                    "date":    r.get("date", ""),
                })

        return json.dumps({
            "query":   query,
            "results": results,
            "count":   len(results),
        }, indent=2)

    except ImportError:
        return json.dumps({
            "error": "duckduckgo_search not installed",
            "install": "pip install duckduckgo-search",
        })
    except Exception as e:
        return json.dumps({"error": str(e), "query": query})


# ── Anomaly detection tool ────────────────────────────────────────────────────

@tool
def run_anomaly_detection(symbol: str) -> str:
    """
    Run the XGBoost + Isolation Forest anomaly detection model for a symbol.
    Returns anomaly score, severity classification, and SHAP feature attributions.
    Use when investigating unusual price or volume behaviour.

    Args:
        symbol: Stock ticker to analyse for anomalies
    """
    try:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from ml.inference.anomaly_inference import predict_anomaly

        result = predict_anomaly(symbol)
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "symbol": symbol})


# ── Tool registry — what each agent has access to ────────────────────────────
RESEARCH_TOOLS  = [web_search_financial_news, search_financial_documents]
SQL_TOOLS       = [query_gold_table, get_symbol_features]
SENTIMENT_TOOLS = [get_symbol_features, get_batch_features, get_top_ranked_symbols]
ANOMALY_TOOLS   = [run_anomaly_detection, get_symbol_features, query_gold_table]
RAG_TOOLS       = [search_financial_documents, get_symbol_features]
REPORT_TOOLS    = [get_symbol_features, get_top_ranked_symbols]

ALL_TOOLS = list({
    web_search_financial_news,
    search_financial_documents,
    query_gold_table,
    get_symbol_features,
    get_batch_features,
    get_top_ranked_symbols,
    run_anomaly_detection,
})
