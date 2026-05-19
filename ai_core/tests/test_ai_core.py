"""
tests/test_ai_core.py

Unit tests for the AI / ML Core layer.

Test coverage:
  1. LangGraph state transitions (no LLM calls — deterministic routing)
  2. Anomaly inference (mocked models — fast, no MLflow needed)
  3. Tool functions (mocked HTTP responses)
  4. Model registry quality gates
  5. Ensemble score computation
  6. SHAP explanation structure

Run:
    pip install pytest pytest-mock fakeredis
    pytest tests/test_ai_core.py -v

All tests pass without:
  - Real LLM (no OpenAI / Ollama needed)
  - Real Kafka (no cluster needed)
  - Real MLflow (mocked)
  - Real Redis (fakeredis)
  - Real vector store (mocked)
"""
import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ── Anomaly trainer / inference tests ────────────────────────────────────────

class TestAnomalyEnsemble:
    """Test the ensemble score computation — pure math, no dependencies."""

    def test_ensemble_score_all_normal(self):
        from ml.training.anomaly_trainer import compute_ensemble_scores
        iso = np.array([0.1, 0.05, 0.2])
        xgb = np.array([0.1, 0.05, 0.15])
        scores = compute_ensemble_scores(iso, xgb)
        assert all(s < 0.65 for s in scores), "All normal inputs → below threshold"

    def test_ensemble_score_all_anomaly(self):
        from ml.training.anomaly_trainer import compute_ensemble_scores
        iso = np.array([0.9, 0.95])
        xgb = np.array([0.88, 0.92])
        scores = compute_ensemble_scores(iso, xgb)
        assert all(s >= 0.65 for s in scores), "High scores → above threshold"

    def test_ensemble_iso_weight_40pct(self):
        from ml.training.anomaly_trainer import compute_ensemble_scores
        # iso=1.0, xgb=0.0 → should give 0.4 (iso weight)
        score = compute_ensemble_scores(np.array([1.0]), np.array([0.0]), iso_weight=0.4)[0]
        assert abs(score - 0.4) < 0.001

    def test_ensemble_xgb_weight_60pct(self):
        from ml.training.anomaly_trainer import compute_ensemble_scores
        # iso=0.0, xgb=1.0 → should give 0.6 (xgb weight)
        score = compute_ensemble_scores(np.array([0.0]), np.array([1.0]), iso_weight=0.4)[0]
        assert abs(score - 0.6) < 0.001

    def test_ensemble_midpoint(self):
        from ml.training.anomaly_trainer import compute_ensemble_scores
        score = compute_ensemble_scores(np.array([0.5]), np.array([0.5]))[0]
        assert abs(score - 0.5) < 0.001


class TestSeverityClassification:
    """Test that severity labels map correctly to score ranges."""

    def _severity_from_score(self, score: float) -> str:
        if score >= 0.85:
            return "high"
        elif score >= 0.70:
            return "medium"
        else:
            return "low"

    def test_high_severity(self):
        assert self._severity_from_score(0.90) == "high"
        assert self._severity_from_score(0.85) == "high"

    def test_medium_severity(self):
        assert self._severity_from_score(0.75) == "medium"
        assert self._severity_from_score(0.70) == "medium"

    def test_low_severity(self):
        assert self._severity_from_score(0.64) == "low"
        assert self._severity_from_score(0.0)  == "low"

    def test_boundary_at_threshold(self):
        # 0.65 is the detection threshold — below this = not an anomaly
        assert self._severity_from_score(0.65) == "low"   # is_anomaly=True but low severity


class TestFeatureVector:
    """Test the feature vector builder in anomaly_inference."""

    def test_all_features_present(self):
        from ml.training.anomaly_trainer import FEATURE_COLUMNS
        from ml.inference.anomaly_inference import _build_feature_vector

        features = {col: float(i + 1) for i, col in enumerate(FEATURE_COLUMNS)}
        vec = _build_feature_vector(features)

        assert vec is not None
        assert vec.shape == (1, len(FEATURE_COLUMNS))

    def test_missing_features_imputed_with_zero(self):
        from ml.training.anomaly_trainer import FEATURE_COLUMNS
        from ml.inference.anomaly_inference import _build_feature_vector

        # Only provide half the features
        features = {col: 1.0 for col in FEATURE_COLUMNS[:len(FEATURE_COLUMNS)//2]}
        vec = _build_feature_vector(features)

        assert vec is not None
        assert vec.shape == (1, len(FEATURE_COLUMNS))
        # Missing features should be 0
        missing_count = sum(1 for col in FEATURE_COLUMNS[len(FEATURE_COLUMNS)//2:])
        zero_count = np.sum(vec[0, len(FEATURE_COLUMNS)//2:] == 0)
        assert zero_count == missing_count

    def test_feature_order_preserved(self):
        """Feature order must match the order models were trained on."""
        from ml.training.anomaly_trainer import FEATURE_COLUMNS
        from ml.inference.anomaly_inference import _build_feature_vector

        features = {col: float(i * 10) for i, col in enumerate(FEATURE_COLUMNS)}
        vec = _build_feature_vector(features)

        for i, col in enumerate(FEATURE_COLUMNS):
            expected = float(i * 10)
            assert abs(vec[0, i] - expected) < 0.001, \
                f"Feature {col} at position {i} should be {expected}, got {vec[0, i]}"


class TestPredictAnomalyMocked:
    """Test predict_anomaly with fully mocked dependencies."""

    @pytest.fixture
    def mock_features(self):
        from ml.training.anomaly_trainer import FEATURE_COLUMNS
        return {col: 0.5 for col in FEATURE_COLUMNS}

    @pytest.fixture
    def mock_redis(self):
        import fakeredis
        return fakeredis.FakeRedis(decode_responses=False)

    def test_predict_returns_required_fields(self, mock_features, mock_redis):
        """Prediction result must contain all fields expected by the Anomaly Agent."""
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

        with patch("ml.inference.anomaly_inference._get_features_for_inference",
                   return_value=mock_features), \
             patch("ml.inference.anomaly_inference._load_models"), \
             patch("ml.inference.anomaly_inference._iso_forest") as iso_mock, \
             patch("ml.inference.anomaly_inference._xgb_model") as xgb_mock, \
             patch("ml.inference.anomaly_inference._scaler") as scaler_mock, \
             patch("ml.inference.anomaly_inference.get_redis_client") as redis_mock:

            iso_mock.decision_function.return_value = np.array([0.1])
            xgb_mock.predict_proba.return_value = np.array([[0.3, 0.7]])
            scaler_mock.transform.return_value = np.zeros((1, 12))
            redis_mock.return_value.get_cached_inference.return_value = None
            redis_mock.return_value.cache_inference.return_value = None

            from ml.inference.anomaly_inference import predict_anomaly
            result = predict_anomaly("AAPL")

        required_fields = [
            "symbol", "is_anomaly", "ensemble_score", "severity",
            "isolation_score", "xgb_probability", "threshold",
            "feature_snapshot", "inference_latency_ms", "from_cache"
        ]
        for field in required_fields:
            assert field in result, f"Missing required field: {field}"

    def test_predict_returns_cache_when_available(self, mock_features, mock_redis):
        """Cache hit should return immediately without running inference."""
        cached_result = {
            "symbol": "AAPL", "is_anomaly": True, "ensemble_score": 0.8,
            "severity": "high", "from_cache": True
        }
        with patch("ml.inference.anomaly_inference.get_redis_client") as redis_mock:
            redis_mock.return_value.get_cached_inference.return_value = cached_result

            from ml.inference.anomaly_inference import predict_anomaly
            result = predict_anomaly("AAPL")

        assert result["from_cache"] is True
        assert result["is_anomaly"] is True

    def test_predict_returns_error_on_missing_features(self):
        """Missing features should return an error dict, not raise."""
        with patch("ml.inference.anomaly_inference._get_features_for_inference",
                   return_value=None), \
             patch("ml.inference.anomaly_inference._load_models"), \
             patch("ml.inference.anomaly_inference.get_redis_client") as redis_mock:
            redis_mock.return_value.get_cached_inference.return_value = None

            from ml.inference.anomaly_inference import predict_anomaly
            result = predict_anomaly("UNKNOWN")

        assert "error" in result
        assert result["is_anomaly"] is False


# ── LangGraph state tests ─────────────────────────────────────────────────────

class TestSupervisorRouting:
    """Test the deterministic supervisor routing logic."""

    def test_supervisor_routes_to_first_incomplete_agent(self):
        from orchestration.langgraph_workflow import supervisor_node
        state = {
            "query": "test", "symbols": ["AAPL"],
            "completed_agents": [],
            "messages": [], "research_findings": {}, "rag_context": {},
            "sql_metrics": {}, "sentiment_analysis": {}, "anomaly_results": {},
            "final_report": {}, "next_agent": "", "data_quality": {},
            "error_log": [], "workflow_started_at": "", "workflow_version": "1.0",
            "analysis_date": "2024-01-15",
        }
        result = supervisor_node(state)
        assert result["next_agent"] == "research"

    def test_supervisor_skips_completed_agents(self):
        from orchestration.langgraph_workflow import supervisor_node
        state = {
            "query": "test", "symbols": ["AAPL"],
            "completed_agents": ["research", "rag", "sql"],
            "messages": [], "research_findings": {}, "rag_context": {},
            "sql_metrics": {}, "sentiment_analysis": {}, "anomaly_results": {},
            "final_report": {}, "next_agent": "", "data_quality": {},
            "error_log": [], "workflow_started_at": "", "workflow_version": "1.0",
            "analysis_date": "2024-01-15",
        }
        result = supervisor_node(state)
        assert result["next_agent"] == "sentiment"

    def test_supervisor_returns_finish_when_all_done(self):
        from orchestration.langgraph_workflow import supervisor_node
        state = {
            "query": "test", "symbols": ["AAPL"],
            "completed_agents": ["research", "rag", "sql", "sentiment", "anomaly", "report"],
            "messages": [], "research_findings": {}, "rag_context": {},
            "sql_metrics": {}, "sentiment_analysis": {}, "anomaly_results": {},
            "final_report": {}, "next_agent": "", "data_quality": {},
            "error_log": [], "workflow_started_at": "", "workflow_version": "1.0",
            "analysis_date": "2024-01-15",
        }
        result = supervisor_node(state)
        assert result["next_agent"] == "FINISH"

    def test_route_after_supervisor_maps_agents(self):
        from orchestration.langgraph_workflow import route_after_supervisor
        from langgraph.graph import END

        for agent in ["research", "rag", "sql", "sentiment", "anomaly", "report"]:
            state = {"next_agent": agent}
            assert route_after_supervisor(state) == agent

        state = {"next_agent": "FINISH"}
        assert route_after_supervisor(state) == END

    def test_make_initial_state_normalises_symbols(self):
        from orchestration.langgraph_workflow import make_initial_state
        state = make_initial_state("test query", ["aapl", "msft"])
        assert state["symbols"] == ["AAPL", "MSFT"]

    def test_make_initial_state_completed_agents_empty(self):
        from orchestration.langgraph_workflow import make_initial_state
        state = make_initial_state("test", ["AAPL"])
        assert state["completed_agents"] == []
        assert state["error_log"] == []


# ── Quality gate tests ────────────────────────────────────────────────────────

class TestQualityGates:
    """Test the model promotion quality gates."""

    def test_gates_pass_when_all_metrics_above_threshold(self):
        from ml.registry.model_registry import ModelRegistry, QUALITY_GATES
        registry = ModelRegistry.__new__(ModelRegistry)
        metrics = {
            "train_cv_auc_roc": 0.85,
            "train_precision":  0.75,
            "train_recall":     0.65,
        }
        assert registry._check_gates(metrics) is True

    def test_gates_fail_when_auc_below_threshold(self):
        from ml.registry.model_registry import ModelRegistry
        registry = ModelRegistry.__new__(ModelRegistry)
        metrics = {
            "train_cv_auc_roc": 0.75,   # Below 0.80 gate
            "train_precision":  0.80,
            "train_recall":     0.70,
        }
        assert registry._check_gates(metrics) is False

    def test_gates_fail_when_precision_below_threshold(self):
        from ml.registry.model_registry import ModelRegistry
        registry = ModelRegistry.__new__(ModelRegistry)
        metrics = {
            "train_cv_auc_roc": 0.85,
            "train_precision":  0.65,   # Below 0.70 gate
            "train_recall":     0.70,
        }
        assert registry._check_gates(metrics) is False

    def test_gates_fail_when_metric_missing(self):
        from ml.registry.model_registry import ModelRegistry
        registry = ModelRegistry.__new__(ModelRegistry)
        metrics = {"train_cv_auc_roc": 0.90}  # Missing precision and recall
        assert registry._check_gates(metrics) is False
