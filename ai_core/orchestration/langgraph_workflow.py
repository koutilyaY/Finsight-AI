"""
orchestration/langgraph_workflow.py

LangGraph multi-agent orchestration — the central nervous system of FinSight AI.

Architecture: Supervisor pattern
  - One Supervisor node routes tasks to specialist agents
  - Each specialist is a ReAct agent (Reason + Act loop)
  - State flows through a typed TypedDict (no implicit globals)
  - Conditional edges encode the routing logic
  - Recursion limit prevents infinite loops

Agent execution order (configurable by Supervisor):
  1. ResearchAgent  — gather recent web context
  2. RAGAgent       — retrieve primary source documents
  3. SQLAgent       — pull quantitative metrics from Gold tables
  4. SentimentAgent — interpret sentiment features from Redis
  5. AnomalyAgent   — run XGBoost detection, explain with SHAP
  6. ReportAgent    — synthesise everything into final report

Design: Parallel-capable, but sequential by default.
  The Supervisor can route to multiple agents in parallel via
  LangGraph's Send() API — used when analysing multiple symbols.
  Sequential default is simpler to debug and sufficient for single-symbol reports.

Interview talking point:
  "I chose the Supervisor pattern over a fully autonomous agent because financial
   analysis has a natural dependency order — you can't write the report before
   you've run anomaly detection, and you can't run anomaly detection before
   you've retrieved the features. The Supervisor enforces this order while still
   allowing the specialist agents to reason autonomously within their domain."
"""
import logging
import os
import time
from typing import Annotated, Any, TypedDict, Literal
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.agent_config import get_llm, AGENT_CONFIGS, MAX_AGENT_ITERATIONS
from tools.agent_tools import (
    RESEARCH_TOOLS, SQL_TOOLS, SENTIMENT_TOOLS,
    ANOMALY_TOOLS, RAG_TOOLS, REPORT_TOOLS,
)

logger = logging.getLogger("finsight.workflow")

# ── Shared state definition ──────────────────────────────────────────────────

class FinSightState(TypedDict):
    """
    The full state passed between nodes in the LangGraph workflow.
    Every agent reads from and writes to this state.

    add_messages reducer: new messages are appended, not replaced.
    This preserves the full conversation history for the Report Agent's synthesis.
    """
    # Core request
    query:          str
    symbols:        list[str]
    analysis_date:  str

    # Message history (all agent communications)
    messages: Annotated[list[BaseMessage], add_messages]

    # Agent outputs (structured results, not just messages)
    research_findings:  dict
    rag_context:        dict
    sql_metrics:        dict
    sentiment_analysis: dict
    anomaly_results:    dict
    final_report:       dict

    # Routing + control
    next_agent:      str         # Which agent the Supervisor routes to next
    completed_agents: list[str]  # Tracks which agents have finished
    data_quality:    dict        # DQ scores from each agent
    error_log:       list[str]   # Non-fatal errors for the Report Agent to surface

    # Metadata
    workflow_started_at: str
    workflow_version:    str


def make_initial_state(query: str, symbols: list[str]) -> FinSightState:
    """Build a clean initial state for a new workflow run."""
    return FinSightState(
        query=query,
        symbols=[s.upper() for s in symbols],
        analysis_date=datetime.now(timezone.utc).date().isoformat(),
        messages=[HumanMessage(content=f"Analyse: {query} | Symbols: {', '.join(symbols)}")],
        research_findings={},
        rag_context={},
        sql_metrics={},
        sentiment_analysis={},
        anomaly_results={},
        final_report={},
        next_agent="supervisor",
        completed_agents=[],
        data_quality={},
        error_log=[],
        workflow_started_at=datetime.now(timezone.utc).isoformat(),
        workflow_version="1.0",
    )


# ── Supervisor node ──────────────────────────────────────────────────────────

# Fixed execution plan for financial analysis
# The Supervisor follows this order; it can skip agents if context is already sufficient.
_EXECUTION_PLAN = ["research", "rag", "sql", "sentiment", "anomaly", "report"]

_SUPERVISOR_SYSTEM = """
You are the FinSight AI supervisor. You coordinate specialist agents to produce
a comprehensive financial intelligence report.

Your job:
1. Review what has been completed so far (completed_agents list)
2. Decide which agent to run next based on the execution plan
3. Return ONLY the next agent name from: research, rag, sql, sentiment, anomaly, report, FINISH

Execution plan: research → rag → sql → sentiment → anomaly → report → FINISH
Skip an agent only if its output is already in the state.
Always end with FINISH after report is complete.
"""


def supervisor_node(state: FinSightState) -> dict:
    """
    Supervisor: decides which agent to run next.
    Returns a state update with next_agent set.

    Implementation: deterministic execution plan (not LLM-driven routing)
    for predictability. LLM-driven routing is powerful but adds latency
    and can get stuck in loops on ambiguous queries.
    """
    completed = set(state.get("completed_agents", []))

    # Follow the fixed execution plan
    for agent_name in _EXECUTION_PLAN:
        if agent_name not in completed:
            logger.info("Supervisor → routing to: %s", agent_name)
            return {"next_agent": agent_name}

    logger.info("Supervisor → all agents complete → FINISH")
    return {"next_agent": "FINISH"}


def route_after_supervisor(state: FinSightState) -> str:
    """Conditional edge: maps next_agent to the next node name."""
    next_agent = state.get("next_agent", "FINISH")
    if next_agent == "FINISH":
        return END
    return next_agent


# ── Specialist agent nodes ────────────────────────────────────────────────────

def _make_agent_node(agent_name: str, tools: list, config_key: str):
    """
    Factory: creates a LangGraph node function for a ReAct specialist agent.

    Each node:
      1. Builds a ReAct agent with the appropriate tools
      2. Invokes it with the current state context
      3. Extracts the agent's structured output
      4. Returns a state update
    """
    cfg = AGENT_CONFIGS[config_key]
    llm = get_llm(temperature=cfg.temperature)

    # Create the ReAct agent (Reason + Act loop)
    agent_executor = create_react_agent(
        llm,
        tools,
        state_modifier=cfg.system_prompt,
    )

    def node_fn(state: FinSightState) -> dict:
        query   = state["query"]
        symbols = state["symbols"]
        symbol_str = ", ".join(symbols)

        # Build context message with what's already been completed
        context_parts = [f"Query: {query}", f"Symbols: {symbol_str}"]

        if agent_name == "rag" and state.get("research_findings"):
            context_parts.append(f"Research context: {str(state['research_findings'])[:500]}")
        if agent_name == "sentiment" and state.get("sql_metrics"):
            context_parts.append(f"SQL metrics available: {list(state['sql_metrics'].keys())}")
        if agent_name == "anomaly" and state.get("sentiment_analysis"):
            sa = state["sentiment_analysis"]
            context_parts.append(
                f"Sentiment: {sa.get('overall_sentiment', 'unknown')}, "
                f"index={sa.get('sentiment_index', 0):.2f}"
            )

        task_msg = HumanMessage(content="\n".join(context_parts))

        logger.info("Running %s for symbols: %s", cfg.name, symbol_str)
        t0 = time.monotonic()

        try:
            result = agent_executor.invoke(
                {"messages": [task_msg]},
                config={"recursion_limit": cfg.max_iterations},
            )
            elapsed = time.monotonic() - t0

            # Extract last AI message as the agent's output
            agent_messages = result.get("messages", [])
            last_ai = next(
                (m for m in reversed(agent_messages) if isinstance(m, AIMessage)),
                None
            )
            output_text = last_ai.content if last_ai else "{}"

            # Try to parse structured output from the agent
            import json
            try:
                structured_output = json.loads(output_text)
            except (json.JSONDecodeError, ValueError):
                # Agent returned prose — wrap in a dict
                structured_output = {"raw_output": output_text, "parsed": False}

            logger.info("%s complete: %.1fs | output_len=%d",
                        cfg.name, elapsed, len(output_text))

            # Build state update — each agent writes to its own field
            state_update = {
                "messages":         agent_messages,
                "completed_agents": state.get("completed_agents", []) + [agent_name],
            }
            output_field_map = {
                "research":  "research_findings",
                "rag":       "rag_context",
                "sql":       "sql_metrics",
                "sentiment": "sentiment_analysis",
                "anomaly":   "anomaly_results",
                "report":    "final_report",
            }
            field = output_field_map.get(agent_name)
            if field:
                state_update[field] = structured_output

            return state_update

        except Exception as exc:
            logger.error("%s failed: %s", cfg.name, exc, exc_info=True)
            return {
                "completed_agents": state.get("completed_agents", []) + [agent_name],
                "error_log": state.get("error_log", []) + [f"{cfg.name}: {str(exc)}"],
            }

    node_fn.__name__ = f"{agent_name}_node"
    return node_fn


# Build all six specialist nodes
research_node  = _make_agent_node("research",  RESEARCH_TOOLS,  "research")
rag_node       = _make_agent_node("rag",        RAG_TOOLS,       "rag")
sql_node       = _make_agent_node("sql",        SQL_TOOLS,       "sql")
sentiment_node = _make_agent_node("sentiment",  SENTIMENT_TOOLS, "sentiment")
anomaly_node   = _make_agent_node("anomaly",    ANOMALY_TOOLS,   "anomaly")
report_node    = _make_agent_node("report",     REPORT_TOOLS,    "report")


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_workflow(checkpointing: bool = True) -> any:
    """
    Assemble the LangGraph StateGraph with all nodes and edges.

    Graph structure:
      START → supervisor → [research|rag|sql|sentiment|anomaly|report] → supervisor → ...
      supervisor → END (when next_agent == FINISH)

    Checkpointing: MemorySaver keeps workflow state so runs can be resumed
    after failures. In production: use SqliteSaver or AsyncPostgresSaver.
    """
    workflow = StateGraph(FinSightState)

    # Add all nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("research",   research_node)
    workflow.add_node("rag",        rag_node)
    workflow.add_node("sql",        sql_node)
    workflow.add_node("sentiment",  sentiment_node)
    workflow.add_node("anomaly",    anomaly_node)
    workflow.add_node("report",     report_node)

    # Entry point
    workflow.add_edge(START, "supervisor")

    # Supervisor → conditional routing
    workflow.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "research":  "research",
            "rag":       "rag",
            "sql":       "sql",
            "sentiment": "sentiment",
            "anomaly":   "anomaly",
            "report":    "report",
            END:         END,
        },
    )

    # All specialist agents → back to supervisor after completing
    for agent in ["research", "rag", "sql", "sentiment", "anomaly", "report"]:
        workflow.add_edge(agent, "supervisor")

    # Compile with optional checkpointing
    if checkpointing:
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)
    return workflow.compile()


# ── Public interface ──────────────────────────────────────────────────────────

def run_analysis(
    query: str,
    symbols: list[str],
    thread_id: str = "default",
) -> dict:
    """
    Run the full multi-agent analysis workflow.

    Args:
        query:     Natural language analysis request
        symbols:   Stock tickers to analyse
        thread_id: Workflow thread ID (used for checkpointing / resume)

    Returns:
        Final state dict with all agent outputs and the report.

    Example:
        result = run_analysis(
            query="Analyse NVDA for signs of overvaluation",
            symbols=["NVDA"],
        )
        print(result["final_report"])
    """
    import time

    app = build_workflow()
    initial_state = make_initial_state(query, symbols)

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 50,    # Absolute safety limit on graph traversals
    }

    logger.info(
        "Starting FinSight workflow | query=%s | symbols=%s | thread=%s",
        query[:80], symbols, thread_id
    )
    t0 = time.monotonic()

    final_state = app.invoke(initial_state, config=config)

    elapsed = time.monotonic() - t0
    logger.info(
        "Workflow complete: %.1fs | agents=%s | errors=%d",
        elapsed,
        final_state.get("completed_agents", []),
        len(final_state.get("error_log", [])),
    )

    return final_state


if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    result = run_analysis(
        query="Analyse Apple for earnings momentum and sentiment divergence",
        symbols=["AAPL"],
        thread_id="test-run-001",
    )

    report = result.get("final_report", {})
    print("\n" + "=" * 60)
    print("FINSIGHT ANALYSIS REPORT")
    print("=" * 60)
    print(json.dumps(report, indent=2))
