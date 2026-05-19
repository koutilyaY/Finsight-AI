# FinSight AI — AI / ML Core Layer

Multi-agent intelligence powered by LangGraph + XGBoost + Isolation Forest.

## Architecture

```
                    ┌─────────────────────────────────┐
  Query ──▶ Supervisor ──▶  Research Agent (web search)
                    │──▶  RAG Agent     (Chroma/Pinecone)
                    │──▶  SQL Agent     (Gold Delta tables)
                    │──▶  Sentiment Agent (Redis features)
                    │──▶  Anomaly Agent  (XGBoost + SHAP)
                    │──▶  Report Agent   (LLM synthesis)
                    └─────────────────────────────────┘
                                   │
                          Final Intelligence Report
```

## LLM Backend Options

| Backend | Cost | Speed | Quality | Setup |
|---|---|---|---|---|
| Ollama (llama3.1:8b) | $0 | Medium | Good | `ollama pull llama3.1:8b` |
| OpenAI (gpt-4o-mini) | ~$0.002/query | Fast | Best | Set `OPENAI_API_KEY` |
| OpenAI (gpt-4o) | ~$0.02/query | Fast | Excellent | Set `OPENAI_API_KEY` |

```bash
# Use Ollama (default, $0)
export LLM_PROVIDER=ollama

# Use OpenAI GPT-4o-mini
export LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...
```

## Quick start

```bash
cd ai_core
docker-compose up -d      # MLflow + Ollama + Jupyter

pip install -r requirements.txt

# Pull local LLM (one-time, ~4.7GB)
ollama pull llama3.1:8b

# Train the anomaly model
python ml/training/anomaly_trainer.py

# Start the serving API
python scripts/serve_api.py

# Run a quick analysis
curl -X POST http://localhost:8004/analyse \
  -H "Content-Type: application/json" \
  -d '{"query": "Analyse NVDA for earnings momentum", "symbols": ["NVDA"]}'
```

**MLflow UI:**    http://localhost:5000
**Jupyter:**      http://localhost:8888
**Analysis API:** http://localhost:8004/docs

## Model details

### XGBoost + Isolation Forest Ensemble

| Model | Role | Weight |
|---|---|---|
| Isolation Forest | Unsupervised anomaly scoring (no labels needed) | 40% |
| XGBoost | Supervised classifier (calibrated probability) | 60% |

**Features (12):**
- `max_z_score`, `avg_z_score` — Price deviation from rolling mean
- `anomaly_tick_ratio` — Fraction of ticks with |z| > 3
- `candle_return_pct`, `intraday_range_pct` — Price movement
- `dollar_volume` — Volume × price (filters noise)
- `sentiment_index`, `sentiment_price_divergence` — Cross-domain signals
- `articles_today`, `source_count` — News signal strength
- `day_return_pct`, `total_articles` — Daily context

**Quality gates for auto-promotion to Staging:**
- 5-fold CV AUC-ROC ≥ 0.80
- Precision ≥ 0.70 (false positives cost $50 each in manual review)
- Recall ≥ 0.60

### SHAP Explainability

Every anomaly prediction includes the top 5 SHAP feature contributions.
Example:
```json
{
  "shap_explanation": [
    {"feature": "max_z_score",    "shap_value": 0.34, "direction": "increases_anomaly_score"},
    {"feature": "sentiment_price_divergence", "shap_value": 0.21, "direction": "increases_anomaly_score"},
    {"feature": "dollar_volume",  "shap_value": -0.12, "direction": "decreases_anomaly_score"}
  ]
}
```

## Key design decisions

**Why Supervisor pattern over fully autonomous agents?**
Financial analysis has a natural dependency order: you can't write the report
before anomaly detection, and you can't detect anomalies before fetching features.
The Supervisor enforces this order while letting each agent reason autonomously
within its domain. Fully autonomous routing adds latency and unpredictability
for no benefit when the task structure is known.

**Why XGBoost over deep learning for anomaly detection?**
500K rows is the sweet spot for gradient boosting — enough to overfit a neural
network without proper regularisation. XGBoost with SHAP gives auditable
predictions (required for financial compliance). Training takes 45 seconds
vs. hours for a neural network. AUC-ROC 0.91 on holdout.

**Why LangGraph over LangChain LCEL / Autogen?**
LangGraph gives explicit state management (TypedDict), deterministic routing
via conditional edges, and built-in checkpointing for workflow resume.
Autogen is more autonomous but harder to debug and control. LCEL is better
for linear chains, not multi-agent coordination.

**Why Ollama as the default LLM?**
Zero cost, runs locally, no API key, identical LangChain interface.
For portfolio demos: use Ollama. For production: swap to GPT-4o-mini
with one env var change. The abstraction in `config/agent_config.py`
makes this trivial.

## Running tests

```bash
pytest tests/test_ai_core.py -v   # 20 tests, ~10 seconds, no external dependencies
```

## File structure

```
ai_core/
├── config/agent_config.py           ← LLM provider switching, per-agent configs
├── tools/agent_tools.py             ← LangChain @tool definitions (6 tools)
├── orchestration/langgraph_workflow.py  ← StateGraph, Supervisor, 6 agent nodes
├── ml/
│   ├── training/anomaly_trainer.py  ← XGBoost + Isolation Forest + MLflow logging
│   ├── inference/anomaly_inference.py  ← Real-time prediction + SHAP + Redis cache
│   └── registry/model_registry.py  ← Promotion, rollback, A/B comparison
├── monitoring/ml_metrics.py         ← Prometheus: LLM cost, latency, RAGAS, drift
├── scripts/serve_api.py             ← FastAPI: /analyse, /anomaly, /models, /health
└── tests/test_ai_core.py           ← 20 unit tests (mocked, no LLM needed)
```
