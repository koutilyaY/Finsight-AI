"""
api/middleware/logging_middleware.py + rate_limit.py
Structured JSON request logging with trace_id correlation.
Sliding window rate limiter backed by Redis.
"""
import json
import logging
import time
import uuid
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

logger = logging.getLogger("finsight.api.middleware")


# ── Structured request logging ────────────────────────────────────────────────

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Log every request as structured JSON with:
      - trace_id: unique per request, injected into response headers
      - method, path, status_code, duration_ms
      - client IP (X-Forwarded-For if behind Nginx)
      - user_agent (truncated)

    The trace_id is added to response headers so it appears in:
      - Jaeger traces (linked by trace_id)
      - Grafana log panel (correlated by trace_id)
      - Datadog / CloudWatch if using those in prod
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        trace_id = str(uuid.uuid4())[:16]
        request.state.trace_id = trace_id

        start = time.monotonic()
        response = await call_next(request)
        duration_ms = round((time.monotonic() - start) * 1000, 2)

        # Get real client IP (behind Nginx)
        client_ip = (
            request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )

        log_record = {
            "trace_id":    trace_id,
            "method":      request.method,
            "path":        request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
            "client_ip":   client_ip,
            "user_agent":  request.headers.get("user-agent", "")[:100],
        }

        if response.status_code >= 500:
            logger.error("Request failed", extra=log_record)
        elif response.status_code >= 400:
            logger.warning("Client error", extra=log_record)
        else:
            logger.info("Request complete", extra=log_record)

        # Inject trace_id so clients can correlate with logs
        response.headers["X-Trace-ID"] = trace_id
        return response


# ── Redis-backed sliding window rate limiter ──────────────────────────────────

class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Per-IP sliding window rate limiter using Redis sorted sets.

    Algorithm: Redis ZADD + ZREMRANGEBYSCORE + ZCARD
      1. Add current timestamp to a sorted set keyed by IP
      2. Remove all timestamps older than the window (60s)
      3. Count remaining timestamps
      4. If count > limit → 429

    Why Redis sorted set vs. a simple counter?
      Sorted set implements a true sliding window — a counter resets at fixed
      intervals (e.g., :00 every minute), which allows 2× the limit if a burst
      straddles the boundary. Sorted set counts actual requests in the last 60s.
    """

    def __init__(
        self,
        app: ASGIApp,
        requests_per_minute: int = 60,
        burst_size: int = 20,
    ) -> None:
        super().__init__(app)
        self.rpm = requests_per_minute
        self.burst = burst_size
        self._redis = None

    def _get_redis(self):
        if self._redis is None:
            import os, sys
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
            from feature_store.redis.client.redis_client import get_redis_client
            self._redis = get_redis_client()._redis
        return self._redis

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip rate limiting for health checks and metrics
        if request.url.path in ("/health", "/ready", "/metrics"):
            return await call_next(request)

        client_ip = (
            request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )

        remaining = self.rpm
        reset_at = int(time.time()) + 60

        try:
            redis = self._get_redis()
            key = f"finsight:ratelimit:{client_ip}"
            now = time.time()
            window_start = now - 60.0   # 60-second window
            reset_at = int(now) + 60

            pipe = redis.pipeline()
            pipe.zadd(key, {str(uuid.uuid4()): now})
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zcard(key)
            pipe.expire(key, 120)
            _, _, request_count, _ = pipe.execute()

            remaining = max(0, self.rpm - request_count)

            if request_count > self.rpm:
                return Response(
                    content=json.dumps({
                        "error": "Rate limit exceeded",
                        "limit": self.rpm,
                        "reset_at": reset_at,
                        "retry_after_seconds": 60,
                    }),
                    status_code=429,
                    media_type="application/json",
                    headers={
                        "X-RateLimit-Limit":     str(self.rpm),
                        "X-RateLimit-Remaining": "0",
                        "X-RateLimit-Reset":     str(reset_at),
                        "Retry-After":           "60",
                    },
                )

        except Exception:
            pass  # Rate limiter failure → allow request (fail open)

        response = await call_next(request)

        # Add rate limit headers to all responses
        try:
            response.headers["X-RateLimit-Limit"]     = str(self.rpm)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
            response.headers["X-RateLimit-Reset"]     = str(reset_at)
        except Exception:
            pass

        return response
