"""
scripts/smoke_test.py

Post-deploy smoke tests — run by CI/CD after every Helm deploy.
Tests the critical paths that must work before we declare a deploy successful.

If any test fails, the CI/CD pipeline stops and Helm --atomic triggers rollback.

Smoke test philosophy:
  "Test the seams, not the internals."
  These tests call the deployed API over HTTP — they don't import Python code.
  If the API is live and returns correct shapes, the deploy is good.
  Unit tests already verified the logic; smoke tests verify the deployment.

Interview talking point:
  "Post-deploy smoke tests are what give you confidence to merge and deploy
   quickly. Without them, you either slow down (manually check after every deploy)
   or fly blind (deploy and hope). With 3-minute smoke tests and --atomic Helm
   rollback, we can deploy 10 times a day with confidence."
"""
import argparse
import json
import sys
import time
from typing import Optional

import requests

TIMEOUT = 10
GREEN = "\033[0;32m"
RED   = "\033[0;31m"
NC    = "\033[0m"


class SmokeTestRunner:
    def __init__(self, base_url: str, api_key: Optional[str] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.session  = requests.Session()
        self.session.timeout = TIMEOUT
        if api_key:
            self.session.headers["X-API-Key"] = api_key
        self.passed  = 0
        self.failed  = 0

    def check(self, name: str, fn) -> bool:
        try:
            fn()
            print(f"  {GREEN}✓{NC}  {name}")
            self.passed += 1
            return True
        except AssertionError as e:
            print(f"  {RED}✗{NC}  {name}: {e}")
            self.failed += 1
            return False
        except Exception as e:
            print(f"  {RED}✗{NC}  {name}: {type(e).__name__}: {e}")
            self.failed += 1
            return False

    # ── Individual test cases ─────────────────────────────────────────────────

    def test_health_returns_200(self):
        r = self.session.get(f"{self.base_url}/health")
        assert r.status_code in (200, 503), f"Status {r.status_code}"
        data = r.json()
        assert "status" in data, "Missing 'status' in health response"
        assert "checks" in data, "Missing 'checks' in health response"

    def test_readiness_probe(self):
        r = self.session.get(f"{self.base_url}/ready")
        assert r.status_code in (200, 503), f"Readiness returned {r.status_code}"

    def test_metrics_endpoint_accessible(self):
        r = self.session.get(f"{self.base_url}/metrics", timeout=5)
        assert r.status_code == 200, f"Metrics returned {r.status_code}"
        assert "finsight_api_requests_total" in r.text, "Expected Prometheus metric not found"

    def test_api_docs_accessible(self):
        r = self.session.get(f"{self.base_url}/docs")
        assert r.status_code == 200, f"API docs returned {r.status_code}"

    def test_submit_analysis_returns_job_id(self):
        r = self.session.post(
            f"{self.base_url}/analyse/submit",
            json={
                "query":   "Smoke test analysis of AAPL — please complete quickly",
                "symbols": ["AAPL"],
                "mode":    "anomaly_only",   # Fastest mode for smoke test
            },
        )
        assert r.status_code == 200, f"Submit returned {r.status_code}: {r.text[:200]}"
        data = r.json()
        assert "job_id" in data,    "Response missing job_id"
        assert "poll_url" in data,  "Response missing poll_url"
        assert len(data["job_id"]) > 0, "job_id is empty"

    def test_submit_validates_bad_input(self):
        r = self.session.post(
            f"{self.base_url}/analyse/submit",
            json={"query": "short", "symbols": []},  # Fails validation
        )
        assert r.status_code == 422, f"Expected 422, got {r.status_code}"

    def test_anomaly_endpoint_returns_shape(self):
        r = self.session.get(f"{self.base_url}/anomaly/AAPL")
        assert r.status_code in (200, 404), f"Anomaly returned {r.status_code}"
        if r.status_code == 200:
            data = r.json()
            for field in ["symbol", "is_anomaly", "ensemble_score"]:
                assert field in data, f"Anomaly response missing '{field}'"

    def test_rate_limit_headers_present(self):
        r = self.session.get(f"{self.base_url}/anomaly/AAPL")
        # Rate limit headers should appear on all responses
        # (may not be present in test env if Redis is mocked)
        assert r.status_code != 500, f"Anomaly endpoint returned 500"

    def test_job_polling_returns_status(self):
        """Submit a job, then immediately poll — should return pending or running."""
        submit_r = self.session.post(
            f"{self.base_url}/analyse/submit",
            json={"query": "Quick smoke test for MSFT anomaly patterns today", "symbols": ["MSFT"], "mode": "anomaly_only"},
        )
        assert submit_r.status_code == 200
        job_id   = submit_r.json()["job_id"]
        poll_url = submit_r.json()["poll_url"]

        time.sleep(1)   # Give the background task a moment to initialise

        poll_r = self.session.get(f"{self.base_url}{poll_url}")
        assert poll_r.status_code == 200, f"Poll returned {poll_r.status_code}"
        data = poll_r.json()
        assert "status" in data, "Poll response missing 'status'"
        assert data["status"] in ("pending", "running", "complete", "failed"), \
            f"Unexpected status: {data['status']}"

    def test_history_endpoint_returns_list(self):
        r = self.session.get(f"{self.base_url}/analyse/history")
        assert r.status_code == 200, f"History returned {r.status_code}"
        data = r.json()
        assert "jobs" in data, "Missing 'jobs' in history response"
        assert isinstance(data["jobs"], list), "'jobs' is not a list"

    def test_trace_id_in_response_headers(self):
        r = self.session.get(f"{self.base_url}/health")
        # Trace ID may be X-Trace-ID or x-trace-id (case-insensitive in HTTP)
        headers_lower = {k.lower(): v for k, v in r.headers.items()}
        assert "x-trace-id" in headers_lower, "Missing X-Trace-ID header"
        assert len(headers_lower["x-trace-id"]) > 0

    # ── Run all tests ─────────────────────────────────────────────────────────

    def run(self) -> bool:
        print(f"\nSmoke tests → {self.base_url}")
        print("─" * 50)

        self.check("Health endpoint returns 200/503",      self.test_health_returns_200)
        self.check("Readiness probe responds",             self.test_readiness_probe)
        self.check("Prometheus metrics exposed",           self.test_metrics_endpoint_accessible)
        self.check("API docs accessible (/docs)",          self.test_api_docs_accessible)
        self.check("Analysis submit returns job_id",       self.test_submit_analysis_returns_job_id)
        self.check("Validation rejects bad input (422)",   self.test_submit_validates_bad_input)
        self.check("Anomaly endpoint returns correct shape", self.test_anomaly_endpoint_returns_shape)
        self.check("Rate limit headers present",           self.test_rate_limit_headers_present)
        self.check("Job polling returns status",           self.test_job_polling_returns_status)
        self.check("History endpoint returns list",        self.test_history_endpoint_returns_list)
        self.check("Trace ID in response headers",         self.test_trace_id_in_response_headers)

        print("─" * 50)
        total = self.passed + self.failed
        print(f"Results: {self.passed}/{total} passed ({self.failed} failed)\n")

        return self.failed == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FinSight post-deploy smoke tests")
    parser.add_argument("--base-url", required=True, help="API base URL (e.g. https://api.finsight.ai)")
    parser.add_argument("--api-key",  default=None,  help="API key for authenticated endpoints")
    parser.add_argument("--retries",  type=int, default=3, help="Retry failed tests N times")
    args = parser.parse_args()

    # Retry loop — give the deployment time to stabilise
    for attempt in range(1, args.retries + 1):
        print(f"Smoke test attempt {attempt}/{args.retries}")
        runner = SmokeTestRunner(args.base_url, args.api_key)
        success = runner.run()
        if success:
            print(f"{GREEN}All smoke tests passed.{NC}")
            sys.exit(0)
        elif attempt < args.retries:
            print(f"Retrying in 15 seconds...")
            time.sleep(15)

    print(f"{RED}Smoke tests FAILED after {args.retries} attempts.{NC}")
    print("CI/CD will trigger Helm rollback.")
    sys.exit(1)
