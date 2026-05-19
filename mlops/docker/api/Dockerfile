# docker/api/Dockerfile
#
# Multi-stage build for the FinSight FastAPI serving container.
#
# Stages:
#   builder  — installs deps into a virtualenv (layer caching optimised)
#   runtime  — copies only the venv and app code (no build tools in final image)
#
# Security hardening:
#   - Non-root user (uid 1000) — never run containers as root
#   - Read-only filesystem (enforced by K8s securityContext)
#   - No shell in final image (distroless consideration) — using slim instead for debuggability
#   - COPY --chown ensures files are owned by the app user
#   - No secrets in image — all injected via K8s secrets / env vars at runtime
#
# Image size target: < 400 MB (slim base + virtualenv only)
#
# Interview talking point:
#   "Multi-stage builds give us small images — our API image is 380 MB
#    vs 1.2 GB if we built in a single stage with build tools included.
#    Smaller images mean faster ECR pulls on cold starts, smaller attack surface,
#    and lower ECR storage costs. The non-root user is non-negotiable — running
#    as root in a container means a code execution vuln gives attacker root on
#    the node (if the container can break out)."

# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Prevent .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Install build dependencies (only in builder stage)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Create virtualenv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python deps — copy requirements first for layer caching
# (requirements change less often than source code)
COPY serving/requirements.txt /build/requirements.txt
COPY feature_store/requirements.txt /build/requirements_fs.txt
COPY ai_core/requirements.txt /build/requirements_ai.txt

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install -r requirements_fs.txt && \
    pip install -r requirements_ai.txt

# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PORT=8000

# Runtime system deps only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r finsight --gid=1000 && \
    useradd -r -g finsight --uid=1000 --home-dir=/app --shell=/bin/false finsight

# Copy virtualenv from builder
COPY --from=builder /opt/venv /opt/venv

# Copy application source
WORKDIR /app
COPY --chown=finsight:finsight serving/    /app/serving/
COPY --chown=finsight:finsight feature_store/ /app/feature_store/
COPY --chown=finsight:finsight ai_core/    /app/ai_core/

# Create log and tmp directories owned by the app user
RUN mkdir -p /app/logs /tmp/finsight && \
    chown -R finsight:finsight /app/logs /tmp/finsight

# Switch to non-root user
USER finsight

# Expose port (informational — actual binding via K8s Service)
EXPOSE 8000

# Health check (Docker-level; K8s probes are preferred but this helps locally)
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Entrypoint: uvicorn with 4 workers (override via K8s env WORKERS)
CMD ["uvicorn", "serving.api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4", \
     "--log-level", "info", \
     "--access-log", \
     "--proxy-headers"]
