"""
monitoring/ml_metrics.py

Prometheus metrics for the AI / ML Core layer.

Key metrics:
  - LLM call latency + token usage (cost tracking)
  - Agent execution time per agent type
  - Workflow end-to-end latency
  - Anomaly model inference latency + score distribution
  - MLflow model version tracking
  - RAGAS scores per query (faithfulness, relevance)

Why track LLM cost metrics?
  "With GPT-4o at $15/1M input tokens, a badly-designed prompt that sends
   50KB of context per query costs 25× more than a well-designed one with 2KB.
   I track token counts per agent so I can see which agent is the most expensive
   and optimise its prompt first. The Redis inference cache cuts LLM calls by
   ~40% for repeated queries within a 10-minute window."
"""
from prometheus_client import Counter, Gauge, Histogram, Summary

# ── LLM metrics ───────────────────────────────────────────────────────────────
LLM_CALL_LATENCY = Histogram(
    "finsight_llm_call_latency_seconds",
    "LLM API call latency from request to first token",
    ["agent", "model", "provider"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
)
LLM_TOKENS_USED = Counter(
    "finsight_llm_tokens_total",
    "Total LLM tokens used (input + output)",
    ["agent", "model", "token_type"],   # token_type: input | output
)
LLM_COST_USD = Counter(
    "finsight_llm_cost_usd_total",
    "Estimated LLM API cost in USD",
    ["agent", "model"],
)
LLM_CACHE_HITS = Counter(
    "finsight_llm_cache_hits_total",
    "LLM inference cache hits (Redis)",
    ["agent", "status"],   # status: hit | miss
)

# ── Agent workflow metrics ─────────────────────────────────────────────────────
AGENT_EXECUTION_TIME = Histogram(
    "finsight_agent_execution_seconds",
    "Individual agent execution time",
    ["agent_name"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)
AGENT_TOOL_CALLS = Counter(
    "finsight_agent_tool_calls_total",
    "Number of tool calls made by each agent",
    ["agent_name", "tool_name", "status"],   # status: success | error
)
WORKFLOW_LATENCY = Histogram(
    "finsight_workflow_latency_seconds",
    "End-to-end workflow execution time (all 6 agents)",
    buckets=[5, 10, 20, 30, 60, 120, 300],
)
WORKFLOW_ERRORS = Counter(
    "finsight_workflow_errors_total",
    "Workflow execution errors by agent",
    ["agent_name", "error_type"],
)
ACTIVE_WORKFLOWS = Gauge(
    "finsight_active_workflows",
    "Number of currently running analysis workflows",
)

# ── ML model metrics ──────────────────────────────────────────────────────────
INFERENCE_LATENCY = Histogram(
    "finsight_ml_inference_latency_ms",
    "Anomaly model inference latency in milliseconds",
    ["model"],   # model: ensemble | xgboost | isolation_forest
    buckets=[1, 2, 5, 10, 20, 50, 100, 200],
)
ANOMALY_SCORE = Gauge(
    "finsight_anomaly_score",
    "Latest ensemble anomaly score per symbol [0, 1]",
    ["symbol"],
)
ANOMALY_FLAGS = Counter(
    "finsight_anomaly_flags_total",
    "Anomalies detected by severity",
    ["symbol", "severity"],   # severity: low | medium | high
)
MODEL_VERSION = Gauge(
    "finsight_model_version",
    "Current production model version (MLflow version number)",
    ["model_name"],
)
PREDICTION_DRIFT = Histogram(
    "finsight_prediction_score_distribution",
    "Distribution of ensemble anomaly scores (monitors for model drift)",
    ["symbol"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0],
)

# ── RAGAS quality metrics ─────────────────────────────────────────────────────
RAG_FAITHFULNESS_SCORE = Histogram(
    "finsight_rag_faithfulness_score",
    "RAGAS faithfulness: fraction of answer grounded in retrieved context",
    ["agent"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
RAG_ANSWER_RELEVANCE = Histogram(
    "finsight_rag_answer_relevance",
    "RAGAS answer relevance: how well the answer addresses the question",
    ["agent"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
HALLUCINATION_RATE = Counter(
    "finsight_hallucination_events_total",
    "Answers where faithfulness < 0.5 (potential hallucination)",
    ["agent"],
)
