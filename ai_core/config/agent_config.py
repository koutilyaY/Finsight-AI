"""
config/agent_config.py

Central configuration for all LangGraph agents.

LLM backend selection:
  OLLAMA (default) → free, local, no API key, Llama 3.1:8b
  OPENAI           → best quality, $0.002/1K tokens, GPT-4o-mini

Switch via LLM_PROVIDER env var:
  export LLM_PROVIDER=ollama    # default — $0 cost
  export LLM_PROVIDER=openai    # for demo / production

Interview talking point:
  "I made the LLM backend swappable so I could develop and test locally with
   Ollama at zero cost, then flip one env var to use GPT-4o-mini for the live
   demo. This also means the system keeps working if OpenAI has downtime —
   we fail over to the local model automatically."
"""
import os
from dataclasses import dataclass, field
from typing import Optional

# ── Provider selection ───────────────────────────────────────────────────────
LLM_PROVIDER   = os.environ.get("LLM_PROVIDER",    "ollama").lower()
OLLAMA_MODEL   = os.environ.get("OLLAMA_MODEL",    "llama3.1:8b")
OLLAMA_BASE    = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OPENAI_MODEL   = os.environ.get("OPENAI_MODEL",    "gpt-4o-mini")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY",  "")

# Feature + vector store endpoints
FEATURE_API_URL      = os.environ.get("FEATURE_API_URL",      "http://localhost:8003")
MLFLOW_TRACKING_URI  = os.environ.get("MLFLOW_TRACKING_URI",  "http://localhost:5000")
GOLD_PATH            = os.environ.get("GOLD_PATH",            "s3a://finsight-gold")
REDIS_URL            = os.environ.get("REDIS_URL",            "redis://localhost:6379")

# Agent behaviour tuning
MAX_AGENT_ITERATIONS = int(os.environ.get("MAX_AGENT_ITERATIONS", "8"))
AGENT_TIMEOUT_S      = int(os.environ.get("AGENT_TIMEOUT_S",      "120"))
INFERENCE_CACHE_TTL  = int(os.environ.get("INFERENCE_CACHE_TTL",  "600"))


def get_llm(temperature: float = 0.1, streaming: bool = False):
    """
    Return a LangChain-compatible LLM instance for the configured provider.

    temperature=0.1 for factual agent reasoning (low creativity).
    temperature=0.7 for the Report Agent (more natural language).
    """
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=temperature,
            streaming=streaming,
            api_key=OPENAI_API_KEY,
            max_retries=3,
        )
    else:
        # Ollama — local, free, requires `ollama pull llama3.1:8b`
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE,
            temperature=temperature,
            num_ctx=8192,          # Context window
            num_predict=2048,      # Max output tokens
        )


@dataclass
class AgentConfig:
    """Per-agent configuration bundle."""
    name:            str
    description:     str
    temperature:     float = 0.1
    max_iterations:  int   = field(default_factory=lambda: MAX_AGENT_ITERATIONS)
    timeout_s:       int   = field(default_factory=lambda: AGENT_TIMEOUT_S)
    cache_ttl:       int   = field(default_factory=lambda: INFERENCE_CACHE_TTL)
    system_prompt:   str   = ""


# ── Per-agent configs ────────────────────────────────────────────────────────
AGENT_CONFIGS = {
    "research": AgentConfig(
        name="ResearchAgent",
        description="Web search agent. Finds recent financial news and analyst opinions.",
        temperature=0.1,
        system_prompt=(
            "You are a financial research agent. Search the web for recent, relevant "
            "financial information. Cite sources. Focus on facts, not speculation. "
            "Return structured JSON with: findings, sources, confidence (0-1)."
        ),
    ),
    "sql": AgentConfig(
        name="SQLAgent",
        description="Queries Gold Delta tables for aggregated financial metrics.",
        temperature=0.0,  # No creativity — exact SQL only
        system_prompt=(
            "You are a SQL analyst. Query the FinSight Gold layer tables to retrieve "
            "financial metrics. Tables: gold_symbol_sentiment, gold_anomaly_signals. "
            "Always filter by symbol and date range. Return structured numeric results."
        ),
    ),
    "sentiment": AgentConfig(
        name="SentimentAgent",
        description="Analyses sentiment features from Redis and interprets market mood.",
        temperature=0.2,
        system_prompt=(
            "You are a financial sentiment analyst. Interpret FinBERT sentiment scores "
            "and article counts to characterise market mood. Consider source diversity. "
            "Return: overall_sentiment (bullish/bearish/neutral), confidence, key_themes."
        ),
    ),
    "anomaly": AgentConfig(
        name="AnomalyAgent",
        description="Runs XGBoost anomaly detection and explains results with SHAP.",
        temperature=0.1,
        system_prompt=(
            "You are a financial anomaly detection agent. Analyse Z-score flags, "
            "volume spikes, and sentiment divergence. Distinguish noise from signal. "
            "Return: is_anomaly (bool), severity (low/medium/high), explanation, "
            "top_contributing_features."
        ),
    ),
    "rag": AgentConfig(
        name="RAGAgent",
        description="Retrieves relevant context from SEC filings, earnings, and news.",
        temperature=0.1,
        system_prompt=(
            "You are a financial document retrieval agent. Use the retrieved context "
            "to answer questions about companies, filings, and market events. "
            "Only answer from retrieved context. If context is insufficient, say so. "
            "Always cite the source document."
        ),
    ),
    "report": AgentConfig(
        name="ReportAgent",
        description="Synthesises all agent outputs into a structured intelligence report.",
        temperature=0.4,  # Higher — report needs readable prose
        system_prompt=(
            "You are a senior financial analyst. Synthesise the findings from all "
            "specialist agents into a clear, structured intelligence report. "
            "Be specific. Cite evidence. Flag uncertainties. "
            "Format: executive_summary, key_findings[], risk_factors[], "
            "sentiment_assessment, anomaly_alerts[], recommendations[], "
            "data_quality_score (0-1)."
        ),
    ),
}
