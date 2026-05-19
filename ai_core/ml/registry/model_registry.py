"""
ml/registry/model_registry.py

MLflow Model Registry helpers — model lifecycle management.

Stages:
  None     → just registered (never validated)
  Staging  → passed automated quality gates (AUC > 0.80, Precision > 0.70)
  Production → approved for live inference (manual approval OR A/B test winner)
  Archived → deprecated, kept for audit

Promotion workflow:
  Training (anomaly_trainer.py)
    → auto-promotes to Staging if quality gates pass
    → sends alert if gates fail
  Staging
    → A/B shadow testing against Production
    → manual promotion to Production via promote_to_production()
    → or automatic promotion if shadow_test_winner() returns True

Interview talking point:
  "I implemented staged model promotion with quality gates because deploying
   a worse model than what's in production is worse than no deployment at all.
   The AUC and precision thresholds are business requirements — our compliance
   team needs 70% precision minimum because false positives trigger manual
   investigation workflows that cost $50 each. That's why precision matters
   more than recall here."
"""
import logging
import os
from datetime import datetime, timezone
from typing import Optional

import mlflow
from mlflow.tracking import MlflowClient

logger = logging.getLogger("finsight.ml.registry")

MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "finsight_anomaly_detector"

# Quality gates for auto-promotion to Staging
QUALITY_GATES = {
    "train_cv_auc_roc":  0.80,   # 5-fold CV AUC
    "train_precision":   0.70,   # False positives are expensive
    "train_recall":      0.60,   # Don't miss too many real anomalies
}


class ModelRegistry:
    """
    High-level interface to MLflow Model Registry for FinSight models.
    """

    def __init__(self) -> None:
        mlflow.set_tracking_uri(MLFLOW_URI)
        self.client = MlflowClient()

    def list_model_versions(self, stage: Optional[str] = None) -> list[dict]:
        """List all versions of the anomaly model, optionally filtered by stage."""
        versions = []
        for suffix in ["isolation_forest", "xgboost"]:
            name = f"{MODEL_NAME}_{suffix}"
            stages = [stage] if stage else ["None", "Staging", "Production", "Archived"]
            for v in self.client.get_latest_versions(name, stages=stages):
                run = self.client.get_run(v.run_id)
                metrics = run.data.metrics

                versions.append({
                    "model":       name,
                    "version":     v.version,
                    "stage":       v.current_stage,
                    "run_id":      v.run_id,
                    "created_at":  datetime.fromtimestamp(
                        v.creation_timestamp / 1000, tz=timezone.utc
                    ).isoformat(),
                    "metrics": {
                        "cv_auc_roc":  metrics.get("train_cv_auc_roc"),
                        "precision":   metrics.get("train_precision"),
                        "recall":      metrics.get("train_recall"),
                        "f1":          metrics.get("train_f1"),
                    },
                    "passed_gates": self._check_gates(metrics),
                })
        return sorted(versions, key=lambda v: v["created_at"], reverse=True)

    def _check_gates(self, metrics: dict) -> bool:
        """Return True if all quality gates pass."""
        for gate_metric, threshold in QUALITY_GATES.items():
            value = metrics.get(gate_metric)
            if value is None or value < threshold:
                return False
        return True

    def promote_to_production(
        self,
        run_id: str,
        approved_by: str = "auto",
        reason: str = "Passed quality gates",
    ) -> bool:
        """
        Promote the models from a specific training run to Production.
        Archives the current Production version first.
        """
        for suffix in ["isolation_forest", "xgboost"]:
            model_name = f"{MODEL_NAME}_{suffix}"

            # Archive current Production
            current_prod = self.client.get_latest_versions(model_name, stages=["Production"])
            for v in current_prod:
                self.client.transition_model_version_stage(
                    name=model_name,
                    version=v.version,
                    stage="Archived",
                )
                logger.info("Archived %s v%s", model_name, v.version)

            # Promote new version
            staging = self.client.get_latest_versions(model_name, stages=["Staging"])
            if not staging:
                logger.error("No Staging version found for %s", model_name)
                return False

            new_version = staging[0].version
            self.client.transition_model_version_stage(
                name=model_name,
                version=new_version,
                stage="Production",
            )

            # Tag with promotion metadata
            self.client.set_model_version_tag(model_name, new_version, "approved_by", approved_by)
            self.client.set_model_version_tag(model_name, new_version, "promotion_reason", reason)
            self.client.set_model_version_tag(
                model_name, new_version, "promoted_at",
                datetime.now(timezone.utc).isoformat()
            )

            logger.info("Promoted %s v%s to Production", model_name, new_version)

        return True

    def compare_staging_vs_production(self) -> dict:
        """
        Compare Staging vs Production model metrics side by side.
        Used to decide whether to promote the Staging model.
        """
        comparison = {}
        for suffix in ["isolation_forest", "xgboost"]:
            model_name = f"{MODEL_NAME}_{suffix}"
            staging    = self.client.get_latest_versions(model_name, stages=["Staging"])
            production = self.client.get_latest_versions(model_name, stages=["Production"])

            def _get_metrics(versions):
                if not versions:
                    return {}
                run = self.client.get_run(versions[0].run_id)
                return {
                    "version": versions[0].version,
                    "cv_auc_roc": run.data.metrics.get("train_cv_auc_roc"),
                    "precision":  run.data.metrics.get("train_precision"),
                    "recall":     run.data.metrics.get("train_recall"),
                    "f1":         run.data.metrics.get("train_f1"),
                }

            comparison[suffix] = {
                "staging":    _get_metrics(staging),
                "production": _get_metrics(production),
                "staging_wins": (
                    (_get_metrics(staging).get("cv_auc_roc") or 0) >
                    (_get_metrics(production).get("cv_auc_roc") or 0)
                ),
            }

        return comparison

    def get_production_run_id(self) -> Optional[str]:
        """Return the run_id of the current Production XGBoost model."""
        versions = self.client.get_latest_versions(
            f"{MODEL_NAME}_xgboost", stages=["Production"]
        )
        return versions[0].run_id if versions else None

    def rollback_production(self) -> bool:
        """
        Roll back Production to the previous version (most recent Archived).
        Used when a Production model causes elevated false positives.
        """
        for suffix in ["isolation_forest", "xgboost"]:
            model_name = f"{MODEL_NAME}_{suffix}"

            # Find the most recent Archived version (the one we just replaced)
            all_versions = self.client.search_model_versions(f"name='{model_name}'")
            archived = [
                v for v in all_versions if v.current_stage == "Archived"
            ]
            if not archived:
                logger.error("No archived version to roll back to for %s", model_name)
                return False

            latest_archived = sorted(archived, key=lambda v: v.last_updated_timestamp)[-1]

            # Demote current Production → Archived
            current_prod = self.client.get_latest_versions(model_name, stages=["Production"])
            for v in current_prod:
                self.client.transition_model_version_stage(
                    name=model_name, version=v.version, stage="Archived"
                )

            # Re-promote previous Archived → Production
            self.client.transition_model_version_stage(
                name=model_name,
                version=latest_archived.version,
                stage="Production",
            )
            self.client.set_model_version_tag(
                model_name, latest_archived.version,
                "rollback_at", datetime.now(timezone.utc).isoformat()
            )
            logger.info("Rolled back %s to v%s", model_name, latest_archived.version)

        # Clear inference cache so rollback takes effect immediately
        try:
            from redis.client.redis_client import get_redis_client
            redis_client = get_redis_client()
            # In production: use SCAN + DEL with pattern finsight:*:inference:anomaly_detector:*
            logger.info("Note: clear Redis inference cache manually after rollback")
        except Exception:
            pass

        return True
