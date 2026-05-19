"""
dashboard/streamlit_app.py

FinSight AI — Live Demo Dashboard.

This is the screen you share in interviews. It demonstrates the full pipeline
end-to-end in a way that's immediately understandable to anyone — no need to
explain Kafka, Delta Lake, or LangGraph. They just see:
  1. Pick a stock
  2. Click "Run Analysis"
  3. Watch 6 AI agents work in real time (SSE stream)
  4. Read the structured intelligence report

Pages:
  🏠 Overview      — Portfolio-wide sentiment heatmap + anomaly scanner
  🔍 Deep Analysis — Single symbol full analysis with agent reasoning traces
  📊 Model Monitor — XGBoost metrics, SHAP charts, prediction distribution
  ⚡ Live Feed     — Real-time market tick anomaly stream

Design: dark theme matches the colour scheme in docker-compose.yml (indigo/slate).
All data pulls from the FastAPI serving layer — no direct database access.
"""
import json
import os
import time
from datetime import datetime, timezone

import requests
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinSight AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE  = os.environ.get("API_BASE_URL",    "http://localhost:8000")
FEAT_BASE = os.environ.get("FEATURE_API_URL", "http://localhost:8003")

WATCHLIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
    "JPM", "V", "MA", "WMT", "JNJ", "XOM", "PG", "CVX",
    "HD", "BAC", "KO", "PEP", "AVGO",
]

# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_data(ttl=60)
def fetch_features_batch(symbols: list[str]) -> dict:
    try:
        r = requests.post(
            f"{FEAT_BASE}/features/batch",
            json={"symbols": symbols, "service_name": "sentiment_agent_feature_service"},
            timeout=10,
        )
        return r.json().get("results", {})
    except Exception:
        return {}


@st.cache_data(ttl=30)
def fetch_anomaly_scan(min_score: float = 0.5) -> dict:
    try:
        r = requests.get(
            f"{API_BASE}/anomaly/batch/scan",
            params={"min_score": min_score},
            timeout=15,
        )
        return r.json()
    except Exception:
        return {"results": [], "symbols_scanned": 0}


@st.cache_data(ttl=60)
def fetch_rankings() -> dict:
    try:
        r = requests.get(f"{API_BASE}/features/rankings", params={"n": 10}, timeout=5)
        return r.json()
    except Exception:
        return {"bullish": {"rankings": []}, "bearish": {"rankings": []}}


def run_analysis_sync(query: str, symbols: list[str], mode: str = "full") -> dict:
    """Submit job and poll until complete (used for demo)."""
    try:
        # Submit
        r = requests.post(
            f"{API_BASE}/analyse/submit",
            json={"query": query, "symbols": symbols, "mode": mode},
            timeout=10,
        )
        job_id = r.json()["job_id"]

        # Poll with progress bar
        progress_bar = st.progress(0.0, text="Initialising agents...")
        max_wait = 120
        start = time.time()

        while time.time() - start < max_wait:
            result = requests.get(f"{API_BASE}/analyse/result/{job_id}", timeout=5).json()
            status   = result.get("status", "pending")
            progress = result.get("progress", 0.0)

            agent_msgs = {
                0.15: "🔍 Research Agent: scanning web sources...",
                0.30: "📄 RAG Agent: retrieving SEC filings & earnings...",
                0.45: "🗄️  SQL Agent: querying Gold Delta tables...",
                0.60: "💬 Sentiment Agent: interpreting FinBERT scores...",
                0.75: "⚠️  Anomaly Agent: running XGBoost ensemble...",
                0.95: "📝 Report Agent: synthesising findings...",
                1.00: "✅ Analysis complete!",
            }
            msg = next(
                (m for threshold, m in sorted(agent_msgs.items()) if progress <= threshold),
                "Processing..."
            )
            progress_bar.progress(float(progress), text=msg)

            if status == "complete":
                progress_bar.empty()
                return result
            elif status == "failed":
                progress_bar.empty()
                st.error(f"Analysis failed: {result.get('error', 'Unknown error')}")
                return {}

            time.sleep(2)

        progress_bar.empty()
        st.warning("Analysis timed out — try again with anomaly_only mode")
        return {}

    except Exception as exc:
        st.error(f"API error: {exc}")
        return {}


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://via.placeholder.com/200x60/6366f1/ffffff?text=FinSight+AI",
             use_column_width=True)
    st.markdown("---")

    selected_page = st.radio(
        "Navigation",
        ["🏠 Overview", "🔍 Deep Analysis", "📊 Model Monitor", "⚡ Live Anomalies"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.caption("**System status**")

    try:
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
        status = health.get("status", "unknown")
        col1, col2 = st.columns(2)
        col1.metric("API", "🟢 OK" if status == "healthy" else "🔴 Error")
        redis_ok = health.get("checks", {}).get("redis", {}).get("healthy", False)
        col2.metric("Redis", "🟢 OK" if redis_ok else "🔴 Error")
    except Exception:
        st.caption("🔴 API unreachable")

    st.markdown("---")
    st.caption("Last refresh: " + datetime.now(timezone.utc).strftime("%H:%M:%S UTC"))
    if st.button("↻ Refresh"):
        st.cache_data.clear()
        st.rerun()


# ── Page: Overview ────────────────────────────────────────────────────────────

if selected_page == "🏠 Overview":
    st.title("📈 FinSight AI — Market Intelligence Overview")
    st.caption(f"Real-time analysis across {len(WATCHLIST)} S&P 500 symbols · Powered by LangGraph + XGBoost")

    # ── Sentiment heatmap ─────────────────────────────────────────────────
    st.subheader("Sentiment Heatmap")
    features = fetch_features_batch(WATCHLIST)

    heatmap_data = []
    for sym in WATCHLIST:
        f = features.get(sym) or {}
        heatmap_data.append({
            "symbol":          sym,
            "sentiment_index": f.get("sentiment_index", 0) or 0,
            "day_return_pct":  f.get("day_return_pct",  0) or 0,
            "total_articles":  f.get("total_articles",  0) or 0,
            "day_volume":      f.get("day_volume",       0) or 0,
        })

    df = pd.DataFrame(heatmap_data)

    fig = go.Figure(go.Treemap(
        labels=df["symbol"],
        parents=["Market"] * len(df),
        values=df["total_articles"].clip(lower=1),
        customdata=df[["sentiment_index", "day_return_pct", "total_articles"]].values,
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Sentiment: %{customdata[0]:.2f}<br>"
            "Return: %{customdata[1]:+.1f}%<br>"
            "Articles: %{customdata[2]}<br>"
            "<extra></extra>"
        ),
        marker=dict(
            colors=df["sentiment_index"],
            colorscale=[[0, "#ef4444"], [0.5, "#94a3b8"], [1, "#22c55e"]],
            cmid=0,
            showscale=True,
            colorbar=dict(title="Sentiment", thickness=15),
        ),
        textfont=dict(size=14, color="white"),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=0, l=0, r=0, b=0),
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Rankings + anomaly scanner ─────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        st.subheader("🟢 Most Bullish")
        rankings = fetch_rankings()
        for r in (rankings.get("bullish", {}).get("rankings") or [])[:5]:
            score = r.get("score", 0)
            st.markdown(
                f"**{r['symbol']}** &nbsp; `{score:+.3f}`",
                help=f"Sentiment index: {score:.3f}",
            )

    with col2:
        st.subheader("🔴 Most Bearish")
        for r in (rankings.get("bearish", {}).get("rankings") or [])[:5]:
            score = r.get("score", 0)
            st.markdown(f"**{r['symbol']}** &nbsp; `{score:+.3f}`")

    with col3:
        st.subheader("⚠️ Anomaly Alerts")
        scan = fetch_anomaly_scan(min_score=0.65)
        flagged = scan.get("results", [])
        if flagged:
            for item in flagged[:5]:
                severity_icon = {"high": "🔴", "medium": "🟡", "low": "⚪"}.get(
                    item.get("severity", "low"), "⚪"
                )
                st.markdown(
                    f"{severity_icon} **{item['symbol']}** — score `{item['score']:.2f}` "
                    f"({item['severity']})"
                )
        else:
            st.success("No anomalies detected above threshold")

    # ── Key metrics row ────────────────────────────────────────────────────
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    bullish_count = sum(1 for f in features.values() if f and (f.get("sentiment_index") or 0) > 0.2)
    bearish_count = sum(1 for f in features.values() if f and (f.get("sentiment_index") or 0) < -0.2)
    anomaly_count = scan.get("flagged", 0)

    m1.metric("Symbols Monitored", len(WATCHLIST))
    m2.metric("Bullish Sentiment", bullish_count, f"+{bullish_count}")
    m3.metric("Bearish Sentiment", bearish_count)
    m4.metric("Active Anomalies", anomaly_count,
              delta_color="inverse" if anomaly_count > 3 else "normal")


# ── Page: Deep Analysis ───────────────────────────────────────────────────────

elif selected_page == "🔍 Deep Analysis":
    st.title("🔍 Deep Analysis — Multi-Agent Intelligence")

    col_left, col_right = st.columns([1, 3])

    with col_left:
        symbol = st.selectbox("Symbol", WATCHLIST, index=WATCHLIST.index("AAPL"))
        query = st.text_area(
            "Analysis query",
            value=f"Analyse {symbol} for earnings momentum, sentiment divergence, and anomalous price behaviour",
            height=100,
        )
        mode = st.selectbox("Mode", ["full", "quick", "anomaly_only"],
                            help="full=all 6 agents (~60s), quick=sentiment+anomaly (~20s), anomaly_only=XGBoost only (~3s)")
        run_btn = st.button("🚀 Run Analysis", use_container_width=True, type="primary")

    with col_right:
        # Feature snapshot
        feats = fetch_features_batch([symbol]).get(symbol) or {}
        if feats:
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Sentiment Index",
                      f"{feats.get('sentiment_index', 0):.3f}",
                      delta=f"{feats.get('sentiment_index', 0):+.3f}")
            f2.metric("Day Return",
                      f"{feats.get('day_return_pct', 0):.2f}%")
            f3.metric("Articles Today",
                      f"{feats.get('total_articles', 0)}")
            f4.metric("Sent-Price Divergence",
                      f"{feats.get('sentiment_price_divergence', 0):.3f}")

        if run_btn:
            with st.spinner("Submitting analysis..."):
                result = run_analysis_sync(query, [symbol], mode)

            if result.get("result"):
                r = result["result"]

                # ── Final report ──────────────────────────────────────────
                report = r.get("final_report", {})
                if report:
                    st.subheader("📋 Intelligence Report")
                    if isinstance(report, dict):
                        summary = report.get("executive_summary") or report.get("raw_output", "")
                        if summary:
                            st.info(summary)

                        findings = report.get("key_findings", [])
                        if findings:
                            st.subheader("Key Findings")
                            for f in findings[:5]:
                                st.markdown(f"• {f}")

                        risks = report.get("risk_factors", [])
                        if risks:
                            st.subheader("Risk Factors")
                            for risk in risks[:3]:
                                st.warning(f"⚠️ {risk}")
                    else:
                        st.write(report)

                # ── Anomaly results ───────────────────────────────────────
                anomaly = r.get("anomaly_results", {})
                if anomaly:
                    st.subheader("⚠️ Anomaly Detection")
                    sym_result = anomaly.get(symbol) or (anomaly if "ensemble_score" in anomaly else {})
                    if sym_result:
                        col_a, col_b, col_c = st.columns(3)
                        col_a.metric("Anomaly Score",
                                     f"{sym_result.get('ensemble_score', 0):.3f}",
                                     delta="FLAGGED" if sym_result.get("is_anomaly") else "Normal",
                                     delta_color="inverse" if sym_result.get("is_anomaly") else "normal")
                        col_b.metric("Severity", sym_result.get("severity", "low").upper())
                        col_c.metric("XGBoost Prob",
                                     f"{sym_result.get('xgb_probability', 0):.3f}")

                        # SHAP chart
                        shap_data = sym_result.get("shap_explanation", [])
                        if shap_data:
                            shap_df = pd.DataFrame(shap_data)
                            fig = px.bar(
                                shap_df,
                                x="shap_value", y="feature",
                                orientation="h",
                                color="shap_value",
                                color_continuous_scale=["#ef4444", "#94a3b8", "#22c55e"],
                                color_continuous_midpoint=0,
                                title="SHAP Feature Contributions",
                            )
                            fig.update_layout(
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                font=dict(color="#f8fafc"),
                                height=260,
                            )
                            st.plotly_chart(fig, use_container_width=True)

                # ── Agent completion status ───────────────────────────────
                completed = r.get("completed_agents", [])
                errors    = r.get("error_log", [])
                elapsed   = result.get("elapsed_s", 0)

                st.markdown("---")
                st.caption(f"Completed in {elapsed:.1f}s · {len(completed)}/6 agents · {len(errors)} errors")
                cols = st.columns(6)
                all_agents = ["research", "rag", "sql", "sentiment", "anomaly", "report"]
                icons = {"research": "🔍", "rag": "📄", "sql": "🗄️",
                         "sentiment": "💬", "anomaly": "⚠️", "report": "📝"}
                for i, agent in enumerate(all_agents):
                    done = agent in completed
                    cols[i].markdown(f"{'✅' if done else '⏳'} {icons.get(agent, '')} {agent.title()}")


# ── Page: Model Monitor ───────────────────────────────────────────────────────

elif selected_page == "📊 Model Monitor":
    st.title("📊 Model Monitor — XGBoost + Isolation Forest")

    # Fetch model info from API
    try:
        model_data = requests.get(f"{API_BASE}/models", timeout=10).json()
        models = model_data.get("models", [])
        comparison = model_data.get("comparison", {})

        if models:
            prod_models = [m for m in models if m.get("stage") == "Production"]
            if prod_models:
                m = prod_models[0]["metrics"]
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("AUC-ROC (CV)", f"{m.get('cv_auc_roc', 0):.4f}",
                            delta="Production model")
                col2.metric("Precision",    f"{m.get('precision', 0):.4f}")
                col3.metric("Recall",       f"{m.get('recall', 0):.4f}")
                col4.metric("F1 Score",     f"{m.get('f1', 0):.4f}")

        # Staging vs Production comparison
        if comparison:
            st.subheader("Staging vs Production")
            rows = []
            for model_type, comp in comparison.items():
                staging = comp.get("staging", {})
                prod = comp.get("production", {})
                rows.append({
                    "Model":           model_type,
                    "Staging AUC":     staging.get("cv_auc_roc", "N/A"),
                    "Production AUC":  prod.get("cv_auc_roc", "N/A"),
                    "Staging wins?":   "✅" if comp.get("staging_wins") else "❌",
                })
            st.table(pd.DataFrame(rows))

    except Exception as exc:
        st.warning(f"MLflow not reachable: {exc}")
        st.info("Start MLflow with: docker-compose up mlflow")

    # Anomaly score distribution (simulated for demo)
    st.subheader("Prediction Score Distribution")
    scan = fetch_anomaly_scan(min_score=0.0)
    results = scan.get("results", [])
    if results:
        scores = [r["score"] for r in results]
        fig = px.histogram(
            x=scores, nbins=20,
            labels={"x": "Ensemble Score", "y": "Count"},
            color_discrete_sequence=["#6366f1"],
            title="Anomaly Score Distribution (current batch)",
        )
        fig.add_vline(x=0.65, line_dash="dash", line_color="#ef4444",
                      annotation_text="Threshold (0.65)")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#f8fafc"), height=300)
        st.plotly_chart(fig, use_container_width=True)


# ── Page: Live Anomalies ──────────────────────────────────────────────────────

elif selected_page == "⚡ Live Anomalies":
    st.title("⚡ Live Anomaly Scanner")
    st.caption("Auto-refreshes every 30 seconds · XGBoost + Isolation Forest ensemble")

    threshold = st.slider("Anomaly score threshold", 0.4, 0.9, 0.65, 0.05)

    scan = fetch_anomaly_scan(min_score=threshold)
    results = scan.get("results", [])
    total_scanned = scan.get("symbols_scanned", 0)

    st.metric("Symbols Scanned", total_scanned, delta=f"{len(results)} flagged")

    if results:
        df = pd.DataFrame(results)
        df["severity_order"] = df["severity"].map({"high": 0, "medium": 1, "low": 2})
        df = df.sort_values(["severity_order", "score"], ascending=[True, False])

        for _, row in df.iterrows():
            severity  = row.get("severity", "low")
            icon      = {"high": "🔴", "medium": "🟡", "low": "⚪"}.get(severity, "⚪")
            score     = row.get("score", 0)
            symbol    = row.get("symbol", "")
            top_feat  = row.get("top_feature", "unknown")

            with st.expander(f"{icon} **{symbol}** — Score: {score:.3f} ({severity})", expanded=severity == "high"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Ensemble Score", f"{score:.3f}")
                c2.metric("Severity", severity.upper())
                c3.metric("Top Driver", top_feat)

                # Quick detail
                if st.button(f"Full anomaly report for {symbol}", key=f"btn_{symbol}"):
                    with st.spinner(f"Running anomaly analysis for {symbol}..."):
                        result = run_analysis_sync(
                            f"Explain the anomaly in {symbol} — what is driving the unusual behaviour?",
                            [symbol],
                            mode="anomaly_only",
                        )
                    if result:
                        st.json(result.get("result", {}))
    else:
        st.success(f"✅ No anomalies detected above {threshold:.2f} threshold")

    # Auto-refresh
    st.markdown("---")
    if st.button("🔄 Refresh scan"):
        st.cache_data.clear()
        st.rerun()
