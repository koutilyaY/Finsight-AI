# docker/ingestion/Dockerfile
# FinSight ingestion service — Kafka producers (NewsAPI, Alpha Vantage, SEC EDGAR)

FROM python:3.11-slim AS builder
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libssl-dev && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY ingestion/requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Optional: Whisper for earnings audio transcription
# Uncomment on GPU nodes only — heavy dep (3.5 GB with model)
# RUN pip install openai-whisper

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH" PYTHONPATH="/app"
RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*
RUN groupadd -r finsight --gid=1000 && useradd -r -g finsight --uid=1000 --home-dir=/app finsight
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=finsight:finsight ingestion/ /app/ingestion/
RUN mkdir -p /app/logs && chown finsight:finsight /app/logs
USER finsight
HEALTHCHECK --interval=30s --timeout=5s CMD curl -f http://localhost:8000/health || exit 1
CMD ["python", "-m", "ingestion.main"]

---

# docker/processing/Dockerfile
# PySpark processing container — Bronze/Silver jobs
# Base: Bitnami Spark (includes Java 17, PySpark 3.5)

FROM bitnami/spark:3.5.1 AS base

# Switch to root to install extra packages, then drop back
USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip curl && rm -rf /var/lib/apt/lists/*

# Install Python packages into the Spark Python environment
COPY processing/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# Copy application code
WORKDIR /app
COPY --chown=1001:root processing/ /app/processing/

# Delta Lake + Kafka JARs (baked into image for faster Spark startup vs. downloading at runtime)
# These are the exact versions pinned in config/spark_session.py
ENV SPARK_EXTRA_CLASSPATH="/app/jars/*"
RUN mkdir -p /app/jars
# In production CI, download these and COPY them in — avoids internet access in K8s pods
# RUN curl -o /app/jars/delta-spark_2.12-3.2.0.jar https://repo1.maven.org/...

USER 1001
ENV PYTHONPATH="/app"
CMD ["python", "/app/processing/bronze/kafka_to_bronze.py", "--topic", "raw.news"]
