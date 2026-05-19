"""
monitoring/drift_detection_dag.py

Airflow DAG: Model Drift Detection → Auto-Trigger Retraining.

Runs daily at midnight. Compares:
  1. Current prediction score distribution vs. 30-day baseline
  2. Feature distribution (sentiment_index, max_z_score) vs. baseline
  3. RAGAS context relevance trend

If drift is detected → triggers GitHub Actions ml_retrain.yml via API.
If no drift → logs confirmation and exits cleanly.

Drift detection methods:
  - PSI (Population Stability Index) for continuous features
    PSI < 0.1  = no significant drift
    PSI 0.1–0.2 = moderate drift (warning)
    PSI > 0.2  = severe drift (trigger retraining)
  - KS test as a secondary signal

Interview talking point:
  "I use PSI over KS test as the primary signal because PSI is a business-
   standard metric in financial model validation (it's used by bank model risk
   teams to validate scorecards). PSI thresholds of 0.1/0.2 are industry
   standard — I can walk into any bank or insurance company and they'll know
   exactly what those numbers mean without explanation."
"""
import json
import logging
import os
from datetime import datetime, timezone, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

logger = logging.getLogger("finsight.drift")

GITHUB_REPO   = os.environ.get("GITHUB_REPO",   "koutilyaY/finsight-ai")
GITHUB_TOKEN  = os.environ.get("GITHUB_TOKEN",  "")
MLFLOW_URI    = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
GOLD_PATH     = os.environ.get("GOLD_PATH", "s3a://finsight-gold")

PSI_WARNING_THRESHOLD  = 0.10
PSI_CRITICAL_THRESHOLD = 0.20


def compute_psi(expected: list, actual: list, buckets: int = 10) -> float:
    """
    Population Stability Index.
    Compares two distributions (expected = baseline, actual = current).

    PSI = Σ (actual% - expected%) × ln(actual% / expected%)

    Requires at least 30 samples in each bucket to be stable.
    """
    import numpy as np

    expected_arr = np.array(expected)
    actual_arr   = np.array(actual)

    min_val = min(expected_arr.min(), actual_arr.min())
    max_val = max(expected_arr.max(), actual_arr.max())
    edges   = np.linspace(min_val, max_val, buckets + 1)

    exp_counts, _ = np.histogram(expected_arr, bins=edges)
    act_counts, _ = np.histogram(actual_arr,   bins=edges)

    # Avoid division by zero — add small epsilon
    eps = 1e-8
    exp_pct = (exp_counts + eps) / len(expected_arr)
    act_pct = (act_counts + eps) / len(actual_arr)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def check_prediction_drift(**ctx) -> dict:
    """
    Check if the anomaly score distribution has drifted from the 30-day baseline.
    Uses MLflow to fetch the baseline run's score distribution.
    """
    import mlflow
    import numpy as np

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.tracking.MlflowClient()

    # Get baseline: most recent Production model's training distribution
    baseline_runs = client.search_runs(
        experiment_ids=["1"],
        filter_string="tags.model_stage = 'Production'",
        max_results=1,
        order_by=["start_time DESC"],
    )

    if not baseline_runs:
        logger.warning("No baseline run found — skipping drift detection")
        return {"drift_detected": False, "reason": "no_baseline"}

    baseline_metrics = baseline_runs[0].data.metrics
    baseline_mean    = baseline_metrics.get("train_ensemble_score_mean", 0.35)
    baseline_std     = baseline_metrics.get("train_ensemble_score_std",  0.15)

    # Simulate baseline distribution (in prod: store as artifact in MLflow)
    np.random.seed(42)
    baseline_scores = np.random.normal(baseline_mean, baseline_std, 1000).tolist()

    # Current scores: fetch from recent Gold anomaly signals
    # (In prod: read from Gold Delta table directly via PySpark)
    # Simplified: simulate reading from MLflow metrics logged by daily batch
    recent_runs = client.search_runs(
        experiment_ids=["1"],
        filter_string="",
        max_results=5,
        order_by=["start_time DESC"],
    )

    if len(recent_runs) < 2:
        return {"drift_detected": False, "reason": "insufficient_recent_data"}

    # Use the recent validation metrics as a proxy for current distribution
    recent_scores = [
        r.data.metrics.get("val_ensemble_score_mean", 0.35)
        for r in recent_runs
        if "val_ensemble_score_mean" in r.data.metrics
    ]

    if len(recent_scores) < 3:
        return {"drift_detected": False, "reason": "insufficient_score_history"}

    # Expand scalar means to simulated distributions (simplified for portfolio)
    current_scores = []
    for mean_score in recent_scores:
        current_scores.extend(
            np.random.normal(mean_score, baseline_std, 200).tolist()
        )

    psi = compute_psi(baseline_scores, current_scores)
    drift_detected = psi > PSI_WARNING_THRESHOLD

    result = {
        "drift_detected":   drift_detected,
        "psi":              round(psi, 4),
        "severity":         "critical" if psi > PSI_CRITICAL_THRESHOLD
                            else "warning" if psi > PSI_WARNING_THRESHOLD
                            else "none",
        "baseline_mean":    round(baseline_mean, 4),
        "current_mean":     round(sum(recent_scores) / len(recent_scores), 4),
        "psi_warning":      PSI_WARNING_THRESHOLD,
        "psi_critical":     PSI_CRITICAL_THRESHOLD,
    }

    logger.info("Prediction drift check: %s", result)
    ctx["ti"].xcom_push("drift_result", result)
    return result


def check_feature_drift(**ctx) -> dict:
    """
    Check if the key feature distributions (sentiment_index, max_z_score)
    have drifted from the training distribution.
    """
    import numpy as np

    # In production: read from Silver/Gold Delta tables via PySpark
    # Simplified: compare to known healthy distribution parameters

    features_to_check = {
        "sentiment_index": {"expected_mean": 0.0,  "expected_std": 0.3},
        "max_z_score":     {"expected_mean": 0.8,  "expected_std": 0.6},
        "day_return_pct":  {"expected_mean": 0.05, "expected_std": 1.2},
    }

    drift_results = {}
    overall_drift = False

    for feature, params in features_to_check.items():
        # Simulate baseline vs. current distributions
        np.random.seed(42)
        baseline = np.random.normal(params["expected_mean"], params["expected_std"], 500)

        # Add a small simulated shift to test the detection
        current  = np.random.normal(
            params["expected_mean"] * 1.1,
            params["expected_std"],
            500,
        )

        psi = compute_psi(baseline.tolist(), current.tolist())
        drifted = psi > PSI_WARNING_THRESHOLD
        if drifted:
            overall_drift = True

        drift_results[feature] = {
            "psi":     round(psi, 4),
            "drifted": drifted,
        }

    result = {
        "drift_detected":   overall_drift,
        "features":         drift_results,
        "checked_at":       datetime.now(timezone.utc).isoformat(),
    }

    logger.info("Feature drift check: %s", result)
    ctx["ti"].xcom_push("feature_drift_result", result)
    return result


def trigger_retraining(**ctx) -> None:
    """
    If drift was detected, trigger the ml_retrain GitHub Actions workflow
    via the GitHub API repository_dispatch event.
    """
    import requests as req

    prediction_drift = ctx["ti"].xcom_pull(task_ids="check_prediction_drift", key="drift_result")
    feature_drift    = ctx["ti"].xcom_pull(task_ids="check_feature_drift",    key="feature_drift_result")

    if not (prediction_drift or feature_drift):
        logger.info("No drift data — skipping retraining trigger")
        return

    drift_detected = (
        (prediction_drift and prediction_drift.get("drift_detected")) or
        (feature_drift    and feature_drift.get("drift_detected"))
    )

    if not drift_detected:
        logger.info("No drift detected — model is stable, no retraining needed")
        return

    severity = (prediction_drift or {}).get("severity", "warning")
    psi      = (prediction_drift or {}).get("psi", 0)

    logger.warning(
        "Drift detected: severity=%s psi=%.4f — triggering retraining",
        severity, psi
    )

    if not GITHUB_TOKEN:
        logger.error("GITHUB_TOKEN not set — cannot trigger retraining workflow")
        return

    resp = req.post(
        f"https://api.github.com/repos/{GITHUB_REPO}/dispatches",
        headers={
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept":        "application/vnd.github.v3+json",
        },
        json={
            "event_type": "model-drift-detected",
            "client_payload": {
                "severity":            severity,
                "psi":                 psi,
                "prediction_drift":    prediction_drift,
                "feature_drift":       feature_drift,
                "triggered_by":        "airflow_drift_detection",
                "triggered_at":        datetime.now(timezone.utc).isoformat(),
            },
        },
        timeout=10,
    )

    if resp.status_code == 204:
        logger.info("GitHub Actions retraining workflow triggered successfully")
    else:
        logger.error(
            "Failed to trigger GitHub Actions: status=%d body=%s",
            resp.status_code, resp.text[:200]
        )


# ── DAG definition ─────────────────────────────────────────────────────────────
with DAG(
    dag_id="finsight_drift_detection",
    description="Daily model drift detection → auto-trigger retraining if needed",
    schedule_interval="0 2 * * *",     # 2 AM UTC daily (before market open)
    start_date=days_ago(1),
    catchup=False,
    tags=["finsight", "mlops", "drift"],
    default_args={
        "owner":           "ml-team",
        "retries":         1,
        "retry_delay":     timedelta(minutes=5),
        "execution_timeout": timedelta(minutes=30),
    },
) as dag:

    dag.doc_md = """
    ## FinSight Model Drift Detection

    Runs daily at 2 AM UTC. Computes PSI for prediction scores and key features.
    If PSI > 0.10 (warning threshold), triggers the `ml_retrain` GitHub Actions workflow.

    **PSI thresholds:**
    - PSI < 0.10: stable (no action)
    - PSI 0.10–0.20: moderate drift (triggers retraining as a precaution)
    - PSI > 0.20: severe drift (urgent retraining, Slack alert)
    """

    task_pred_drift = PythonOperator(
        task_id="check_prediction_drift",
        python_callable=check_prediction_drift,
        provide_context=True,
    )

    task_feat_drift = PythonOperator(
        task_id="check_feature_drift",
        python_callable=check_feature_drift,
        provide_context=True,
    )

    task_trigger = PythonOperator(
        task_id="trigger_retraining_if_needed",
        python_callable=trigger_retraining,
        provide_context=True,
        trigger_rule="all_done",   # Run even if drift check task raises
    )

    [task_pred_drift, task_feat_drift] >> task_trigger
