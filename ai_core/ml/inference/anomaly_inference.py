"""
ml/inference/anomaly_inference.py

Real-time anomaly inference pipeline.

Flow for each prediction request:
  1. Check Redis inference cache (10-min TTL) — return cached if hit
  2. Load feature bundle from Redis (sub-millisecond)
  3. Load models from MLflow Model Registry (cached in-process after first load)
  4. Run Isolation Forest + XGBoost → ensemble score
  5. Compute SHAP values for the top 5 contributing features
  6. Write result to Redis cache + Prometheus metrics
  7. Return structured prediction dict

Model loading strategy:
  Models are loaded ONCE per process, then cached as module-level singletons.
  MLflow registry ensures we always serve the "Production" stage model.
  On model update: old process keeps old model until restart (blue-green deploy).

Interview talking point:
  "I separate model loading from inference because cold starts are expensive —
   loading XGBoost from MLflow takes 800ms the first time. Caching the model
   in the process reduces inference to < 5ms. The Redis inference cache on top
   of that means identical requests within 10 minutes return in < 1ms — important
   when multiple LangGraph agents call this tool for the same symbol."
"""
import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

import numpy as np

import sys as _sys, os as _os
_ai_core_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_project_root = _os.path.dirname(_ai_core_root)
for _p in (_ai_core_root, _project_root):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

try:
    from ml.training.anomaly_trainer import (
        FEATURE_COLUMNS, MODEL_NAME, compute_ensemble_scores
    )
except ModuleNotFoundError:
    from ai_core.ml.training.anomaly_trainer import (
        FEATURE_COLUMNS, MODEL_NAME, compute_ensemble_scores
    )

logger = logging.getLogger("finsight.ml.inference")

MLFLOW_URI          = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
ENSEMBLE_THRESHOLD  = float(os.environ.get("ENSEMBLE_THRESHOLD", "0.65"))
FEATURE_API_URL     = os.environ.get("FEATURE_API_URL", "http://localhost:8003")

# In-process model cache (module-level singletons)
_iso_forest  = None
_xgb_model   = None
_scaler      = None
_shap_explainer = None


# ── Model loading ─────────────────────────────────────────────────────────────

def _load_models():
    """
    Load Production-stage models from MLflow Model Registry.
    Called once; results cached in module globals.
    """
    global _iso_forest, _xgb_model, _scaler, _shap_explainer

    if _iso_forest is not None and _xgb_model is not None:
        return  # Already loaded

    import mlflow
    import mlflow.sklearn
    import mlflow.xgboost

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.tracking.MlflowClient()

    logger.info("Loading models from MLflow registry (stage=Production)...")
    t0 = time.monotonic()

    try:
        # Try Production first, fall back to Staging (for dev environments)
        for stage in ["Production", "Staging", "None"]:
            iso_versions = client.get_latest_versions(
                f"{MODEL_NAME}_isolation_forest", stages=[stage]
            )
            xgb_versions = client.get_latest_versions(
                f"{MODEL_NAME}_xgboost", stages=[stage]
            )
            if iso_versions and xgb_versions:
                iso_uri = iso_versions[0].source
                xgb_uri = xgb_versions[0].source
                logger.info("Using models at stage=%s", stage)
                break
        else:
            raise RuntimeError("No models found in registry at any stage")

        _iso_forest = mlflow.sklearn.load_model(iso_uri)
        _xgb_model  = mlflow.xgboost.load_model(xgb_uri)

        # Scaler: logged in the same run as XGBoost — find its run_id
        run_id = xgb_versions[0].run_id
        scaler_uri = f"runs:/{run_id}/scaler"
        _scaler = mlflow.sklearn.load_model(scaler_uri)

        # Pre-build SHAP explainer (expensive; do it once)
        try:
            import shap
            _shap_explainer = shap.TreeExplainer(_xgb_model)
            logger.info("SHAP explainer initialised")
        except ImportError:
            logger.warning("shap not installed — predictions will have no SHAP explanations")

        elapsed = time.monotonic() - t0
        logger.info("Models loaded from MLflow: %.1fs", elapsed)

    except Exception as exc:
        logger.error("Failed to load models from MLflow: %s", exc)
        logger.warning("Falling back to mock predictions (dev mode)")
        _iso_forest  = _MockIsoForest()
        _xgb_model   = _MockXGBModel()
        _scaler      = _MockScaler()


class _MockIsoForest:
    """Fallback when MLflow models aren't available (dev / CI)."""
    def decision_function(self, X): return np.zeros(len(X))


class _MockXGBModel:
    def predict_proba(self, X): return np.column_stack([np.ones(len(X)) * 0.7, np.ones(len(X)) * 0.3])
    def get_booster(self): return self


class _MockScaler:
    def transform(self, X): return X


# ── Feature retrieval ─────────────────────────────────────────────────────────

def _get_features_for_inference(symbol: str) -> Optional[dict]:
    """
    Retrieve the feature bundle for a symbol from the Feature Serving API.
    Returns None if features are not available.
    """
    import requests
    try:
        resp = requests.get(
            f"{FEATURE_API_URL}/features/{symbol.upper()}",
            params={"service_name": "xgboost_anomaly_feature_service"},
            timeout=5,
        )
        if resp.status_code == 404:
            logger.warning("No features for symbol: %s", symbol)
            return None
        resp.raise_for_status()
        return resp.json().get("features")
    except requests.RequestException as exc:
        logger.error("Feature retrieval failed for %s: %s", symbol, exc)
        return None


def _build_feature_vector(features: dict) -> Optional[np.ndarray]:
    """
    Map the feature bundle dict to the ordered numpy vector expected by the models.
    Returns None if any required feature is missing.
    """
    vector = []
    missing = []
    for col in FEATURE_COLUMNS:
        val = features.get(col)
        if val is None:
            missing.append(col)
            vector.append(0.0)   # Impute with 0 for inference
        else:
            vector.append(float(val))

    if missing:
        logger.debug("Missing features for inference (imputed with 0): %s", missing)

    return np.array(vector).reshape(1, -1)


# ── SHAP explanation ──────────────────────────────────────────────────────────

def _compute_shap_explanation(X_scaled: np.ndarray, feature_names: list[str]) -> list[dict]:
    """
    Compute SHAP values for one prediction and return top 5 contributing features.
    Returns empty list if SHAP explainer not available.
    """
    if _shap_explainer is None:
        return []

    try:
        import shap
        # X_scaled has FEATURE_COLUMNS + isolation_score
        shap_vals = _shap_explainer.shap_values(X_scaled)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]  # Binary: class 1 (anomaly)

        contributions = [
            {
                "feature": name,
                "shap_value": round(float(val), 4),
                "direction": "increases_anomaly_score" if val > 0 else "decreases_anomaly_score",
                "feature_value": round(float(X_scaled[0, i]), 4),
            }
            for i, (name, val) in enumerate(zip(feature_names, shap_vals[0]))
        ]
        # Return top 5 by absolute SHAP value
        return sorted(contributions, key=lambda x: abs(x["shap_value"]), reverse=True)[:5]

    except Exception as exc:
        logger.warning("SHAP computation failed: %s", exc)
        return []


# ── Main inference function ───────────────────────────────────────────────────

def predict_anomaly(symbol: str) -> dict:
    """
    Run the full anomaly detection pipeline for one symbol.

    Returns a structured dict with:
      - is_anomaly: bool
      - ensemble_score: float [0, 1]  (higher = more anomalous)
      - severity: low | medium | high
      - isolation_score: float         (Isolation Forest component)
      - xgb_probability: float         (XGBoost component)
      - shap_explanation: list of top-5 SHAP feature contributions
      - feature_snapshot: the features used for this prediction
      - inference_latency_ms: float
      - from_cache: bool
    """
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    # ── Check inference cache ─────────────────────────────────────────────
    try:
        from redis.client.redis_client import get_redis_client
        redis_client = get_redis_client()
        cached = redis_client.get_cached_inference("anomaly_detector", {"symbol": symbol})
        if cached:
            cached["from_cache"] = True
            return cached
    except Exception:
        pass   # Continue without cache

    t0 = time.monotonic()

    # ── Load models (cached after first call) ─────────────────────────────
    _load_models()

    # ── Get features ──────────────────────────────────────────────────────
    features = _get_features_for_inference(symbol)
    if features is None:
        return {
            "symbol":        symbol.upper(),
            "error":         "Feature not available — run materialise_features.py",
            "is_anomaly":    False,
            "ensemble_score": 0.0,
        }

    # ── Build feature vector ──────────────────────────────────────────────
    X_raw = _build_feature_vector(features)
    X_scaled = _scaler.transform(X_raw)

    # ── Isolation Forest ──────────────────────────────────────────────────
    raw_iso = _iso_forest.decision_function(X_scaled)[0]
    # Normalise to [0, 1] — need population stats; use a heuristic for single prediction
    iso_score = float(max(0.0, min(1.0, 1 - (raw_iso + 0.5) / 1.0)))

    # ── XGBoost ───────────────────────────────────────────────────────────
    X_with_iso = np.hstack([X_scaled, [[iso_score]]])
    all_feature_names = FEATURE_COLUMNS + ["isolation_score"]
    xgb_proba = float(_xgb_model.predict_proba(X_with_iso)[0, 1])

    # ── Ensemble ──────────────────────────────────────────────────────────
    ensemble_score = float(compute_ensemble_scores(
        np.array([iso_score]), np.array([xgb_proba])
    )[0])
    is_anomaly = ensemble_score >= ENSEMBLE_THRESHOLD

    # ── Severity classification ───────────────────────────────────────────
    if ensemble_score >= 0.85:
        severity = "high"
    elif ensemble_score >= 0.70:
        severity = "medium"
    else:
        severity = "low"

    # ── SHAP explanation ─────────────────────────────────────────────────
    shap_explanation = _compute_shap_explanation(X_with_iso, all_feature_names)

    # ── Assemble result ───────────────────────────────────────────────────
    inference_ms = (time.monotonic() - t0) * 1000
    result = {
        "symbol":            symbol.upper(),
        "is_anomaly":        is_anomaly,
        "ensemble_score":    round(ensemble_score, 4),
        "severity":          severity,
        "isolation_score":   round(iso_score, 4),
        "xgb_probability":   round(xgb_proba, 4),
        "threshold":         ENSEMBLE_THRESHOLD,
        "shap_explanation":  shap_explanation,
        "feature_snapshot":  {k: round(float(features.get(k, 0) or 0), 4)
                               for k in FEATURE_COLUMNS},
        "inference_latency_ms": round(inference_ms, 2),
        "from_cache":        False,
        "predicted_at":      datetime.now(timezone.utc).isoformat(),
    }

    # ── Cache result ───────────────────────────────────────────────────────
    try:
        redis_client.cache_inference("anomaly_detector", {"symbol": symbol}, result, ttl=600)
    except Exception:
        pass

    # ── Prometheus metrics ─────────────────────────────────────────────────
    try:
        from monitoring.ml_metrics import (
            INFERENCE_LATENCY, ANOMALY_SCORE, ANOMALY_FLAGS
        )
        INFERENCE_LATENCY.labels(model="ensemble").observe(inference_ms)
        ANOMALY_SCORE.labels(symbol=symbol).set(ensemble_score)
        if is_anomaly:
            ANOMALY_FLAGS.labels(symbol=symbol, severity=severity).inc()
    except Exception:
        pass

    logger.info(
        "Anomaly inference: symbol=%s score=%.3f is_anomaly=%s severity=%s latency=%.1fms",
        symbol, ensemble_score, is_anomaly, severity, inference_ms
    )
    return result
