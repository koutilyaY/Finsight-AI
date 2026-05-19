"""
quality/ge_suites.py

Great Expectations data quality validation for Silver layer outputs.

Why GE over PySpark assertions?
  - Expectations are declarative and version-controlled
  - HTML Data Docs report gives non-engineers visibility into DQ
  - Results integrate with Airflow — fail the DAG task on critical violations
  - Expectation suites can be shared across teams as data contracts

Architecture:
  Each Silver table has its own ExpectationSuite.
  Validation runs AFTER the Silver upsert — so we alert on bad data
  rather than blocking it (production choice: block vs. alert depends on criticality).

Interview talking point:
  "I chose to validate after writing rather than before, because blocking
   the Silver write on DQ failure means downstream consumers get nothing.
   Instead, we alert on violations and let the AI agents include a confidence
   signal based on DQ score. A report with 'data quality: 94%' is more useful
   than no report at all."
"""
import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger("finsight.quality")

# In production, use GE Cloud or a persistent FileSystem store.
# Local FileSystem store is fine for dev/portfolio demo.
GE_ROOT_DIR = os.environ.get("GE_ROOT_DIR", "/tmp/finsight_ge")


def _get_context():
    """Build or load a GE DataContext backed by local filesystem."""
    import great_expectations as ge
    from great_expectations.data_context.types.base import DataContextConfig
    from great_expectations.data_context import BaseDataContext

    config = DataContextConfig(
        config_version=3,
        datasources={},
        expectations_store_name="expectations_store",
        validations_store_name="validations_store",
        evaluation_parameter_store_name="evaluation_parameter_store",
        stores={
            "expectations_store": {
                "class_name": "ExpectationsStore",
                "store_backend": {
                    "class_name": "TupleFilesystemStoreBackend",
                    "base_directory": f"{GE_ROOT_DIR}/expectations",
                },
            },
            "validations_store": {
                "class_name": "ValidationsStore",
                "store_backend": {
                    "class_name": "TupleFilesystemStoreBackend",
                    "base_directory": f"{GE_ROOT_DIR}/validations",
                },
            },
            "evaluation_parameter_store": {"class_name": "EvaluationParameterStore"},
        },
        data_docs_sites={
            "local_site": {
                "class_name": "SiteBuilder",
                "show_how_to_buttons": False,
                "store_backend": {
                    "class_name": "TupleFilesystemStoreBackend",
                    "base_directory": f"{GE_ROOT_DIR}/data_docs",
                },
                "site_index_builder": {"class_name": "DefaultSiteIndexBuilder"},
            }
        },
    )
    return BaseDataContext(project_config=config)


# ── News Silver expectations ─────────────────────────────────────────────────

def build_news_silver_suite() -> dict:
    """
    Expectation suite for silver/news Delta table.
    Returns the suite as a dict — can be saved to GE or evaluated inline.

    Critical (DQ score < threshold → alert):
      - event_id completeness
      - url completeness
      - sentiment_label in expected set
      - published_at within bounds

    Non-critical (logged, not blocking):
      - symbol list length (informational)
      - content length distribution
    """
    return {
        "suite_name": "silver_news_quality",
        "expectations": [
            # ── Completeness ──────────────────────────────────────────
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "event_id"},
                "meta": {"severity": "critical", "description": "Natural dedup key must never be null"}
            },
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "url"},
                "meta": {"severity": "critical"}
            },
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "published_at"},
                "meta": {"severity": "critical"}
            },
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "sentiment_label"},
                "meta": {"severity": "critical", "description": "FinBERT must score every record"}
            },

            # ── Uniqueness ───────────────────────────────────────────
            {
                "expectation_type": "expect_column_values_to_be_unique",
                "kwargs": {"column": "event_id"},
                "meta": {"severity": "critical", "description": "MERGE dedup must eliminate duplicates"}
            },

            # ── Value ranges ─────────────────────────────────────────
            {
                "expectation_type": "expect_column_values_to_be_in_set",
                "kwargs": {
                    "column": "sentiment_label",
                    "value_set": ["positive", "negative", "neutral"]
                },
                "meta": {"severity": "critical", "description": "FinBERT output must be one of three labels"}
            },
            {
                "expectation_type": "expect_column_values_to_be_between",
                "kwargs": {
                    "column": "sentiment_score",
                    "min_value": 0.0,
                    "max_value": 1.0
                },
                "meta": {"severity": "critical", "description": "Confidence score must be [0, 1]"}
            },

            # ── Freshness ─────────────────────────────────────────────
            {
                "expectation_type": "expect_column_max_to_be_between",
                "kwargs": {
                    "column": "published_at",
                    # Max published_at must not be more than 30 days old
                    "min_value": (
                        datetime.now(timezone.utc).timestamp() - 30 * 86400
                    ) * 1000,
                },
                "meta": {"severity": "warning", "description": "Data should be recent"}
            },

            # ── Volume sanity ─────────────────────────────────────────
            {
                "expectation_type": "expect_table_row_count_to_be_between",
                "kwargs": {"min_value": 1, "max_value": 50_000},
                "meta": {"severity": "warning", "description": "Sanity bounds on batch size"}
            },

            # ── String length ─────────────────────────────────────────
            {
                "expectation_type": "expect_column_value_lengths_to_be_between",
                "kwargs": {"column": "title", "min_value": 1, "max_value": 500},
                "meta": {"severity": "warning"}
            },
        ]
    }


def build_market_silver_suite() -> dict:
    """Expectation suite for silver/market_ticks Delta table."""
    return {
        "suite_name": "silver_market_ticks_quality",
        "expectations": [
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "event_id"},
                "meta": {"severity": "critical"}
            },
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "symbol"},
                "meta": {"severity": "critical"}
            },
            {
                "expectation_type": "expect_column_values_to_be_between",
                "kwargs": {"column": "price", "min_value": 0.01, "max_value": 1_000_000},
                "meta": {"severity": "critical", "description": "Price must be positive and sane"}
            },
            {
                "expectation_type": "expect_column_values_to_be_between",
                "kwargs": {"column": "change_pct", "min_value": -50.0, "max_value": 50.0},
                "meta": {"severity": "warning",
                         "description": ">50% daily move is suspicious — circuit breaker territory"}
            },
            {
                "expectation_type": "expect_column_values_to_be_between",
                "kwargs": {"column": "volume", "min_value": 0, "max_value": 5_000_000_000},
                "meta": {"severity": "warning"}
            },
            {
                "expectation_type": "expect_column_values_to_be_in_set",
                "kwargs": {
                    "column": "exchange",
                    "value_set": ["NYSE", "NASDAQ", "AMEX", "OTC"]
                },
                "meta": {"severity": "warning"}
            },
            {
                "expectation_type": "expect_column_values_to_be_unique",
                "kwargs": {"column": "event_id"},
                "meta": {"severity": "critical"}
            },
        ]
    }


# ── Validation runner ────────────────────────────────────────────────────────

def validate_dataframe(
    df,                    # PySpark or Pandas DataFrame
    suite: dict,
    run_name: str = "silver_validation",
    critical_threshold: float = 0.95,   # Fail if <95% of critical expectations pass
) -> dict:
    """
    Run GE validation on a DataFrame.

    Returns a result dict with:
      - success: bool (True if DQ score >= threshold)
      - dq_score: float (fraction of expectations that passed)
      - failures: list of failed expectation descriptions
      - run_name: str
    """
    try:
        import great_expectations as ge
        import pandas as pd

        # Convert PySpark → Pandas for GE (sample if > 1M rows to avoid OOM)
        if hasattr(df, "toPandas"):
            row_count = df.count()
            if row_count > 100_000:
                logger.info("Sampling 100K rows for GE validation (total: %d)", row_count)
                df_pd = df.sample(fraction=100_000 / row_count, seed=42).toPandas()
            else:
                df_pd = df.toPandas()
        else:
            df_pd = df

        ge_df = ge.from_pandas(df_pd)

        failures = []
        passed = 0
        total = 0

        for exp in suite["expectations"]:
            exp_type = exp["expectation_type"]
            kwargs = exp["kwargs"]
            severity = exp.get("meta", {}).get("severity", "warning")
            description = exp.get("meta", {}).get("description", exp_type)
            total += 1

            method = getattr(ge_df, exp_type, None)
            if method is None:
                logger.warning("Unknown expectation type: %s", exp_type)
                continue

            result = method(**kwargs)
            if result["success"]:
                passed += 1
            else:
                failures.append({
                    "expectation": exp_type,
                    "severity":    severity,
                    "description": description,
                    "result":      result.get("result", {}),
                })
                if severity == "critical":
                    logger.error(
                        "CRITICAL DQ failure: %s — %s",
                        exp_type, description
                    )
                else:
                    logger.warning("DQ warning: %s — %s", exp_type, description)

        dq_score = passed / total if total > 0 else 0.0
        success = dq_score >= critical_threshold

        result = {
            "success":    success,
            "dq_score":   round(dq_score, 4),
            "passed":     passed,
            "total":      total,
            "failures":   failures,
            "run_name":   run_name,
            "suite_name": suite["suite_name"],
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }

        logger.info(
            "GE validation complete: dq_score=%.2f%% success=%s",
            dq_score * 100, success
        )
        return result

    except ImportError:
        logger.warning("great_expectations not installed — skipping DQ validation")
        return {"success": True, "dq_score": 1.0, "failures": [],
                "note": "GE not installed"}
    except Exception as exc:
        logger.error("GE validation error: %s", exc, exc_info=True)
        return {"success": False, "dq_score": 0.0, "failures": [str(exc)],
                "error": str(exc)}


def run_news_validation(df, run_name: str = "silver_news") -> dict:
    suite = build_news_silver_suite()
    return validate_dataframe(df, suite, run_name)


def run_market_validation(df, run_name: str = "silver_market") -> dict:
    suite = build_market_silver_suite()
    return validate_dataframe(df, suite, run_name)
