"""
config/spark_session.py

Single place that builds a SparkSession with all the right JARs and configs.
Every job imports get_spark() — never creates its own SparkSession.

JAR versions are pinned. Changing Spark → Delta Lake version mapping breaks silently;
always check: https://docs.delta.io/latest/releases.html#compatibility-with-apache-spark
"""
import os
from pyspark.sql import SparkSession

# S3 / MinIO endpoint — swapped for real AWS S3 in prod via env var
S3_ENDPOINT      = os.environ.get("S3_ENDPOINT",      "http://minio:9000")
S3_ACCESS_KEY    = os.environ.get("S3_ACCESS_KEY",    "")  # set via MINIO_ROOT_USER / .env
S3_SECRET_KEY    = os.environ.get("S3_SECRET_KEY",    "")  # set via MINIO_ROOT_PASSWORD / .env
KAFKA_BOOTSTRAP  = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")

# Delta Lake paths (s3a:// in prod, local path supported for unit tests)
BRONZE_BASE = os.environ.get("BRONZE_PATH", "s3a://finsight-bronze")
SILVER_BASE = os.environ.get("SILVER_PATH", "s3a://finsight-silver")
GOLD_BASE   = os.environ.get("GOLD_PATH",   "s3a://finsight-gold")
CHECKPOINT  = os.environ.get("CHECKPOINT_PATH", "s3a://finsight-checkpoints")

# Delta Lake + Kafka JARs — Spark 3.5.1 + Delta 3.2.0
_PACKAGES = ",".join([
    "io.delta:delta-spark_2.12:3.2.0",
    "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1",
    "org.apache.kafka:kafka-clients:3.6.0",
    "io.confluent:kafka-schema-registry-client:7.6.0",
    "org.apache.spark:spark-avro_2.12:3.5.1",
    "org.apache.hadoop:hadoop-aws:3.3.4",
    "com.amazonaws:aws-java-sdk-bundle:1.12.262",
])


def get_spark(
    app_name: str,
    master: str = "spark://spark-master:7077",
    shuffle_partitions: int = 8,     # Low for dev; 200+ in prod
    enable_streaming: bool = False,
) -> SparkSession:
    """
    Build (or reuse) a SparkSession for FinSight processing jobs.

    Args:
        app_name: Shown in Spark UI — use job-specific names for traceability.
        master: spark:// URL for cluster, "local[*]" for unit tests.
        shuffle_partitions: spark.sql.shuffle.partitions. Keep low locally.
        enable_streaming: Adds micro-batch streaming tuning if True.
    """
    builder = (
        SparkSession.builder
        .appName(f"FinSight.{app_name}")
        .master(master)
        .config("spark.jars.packages", _PACKAGES)

        # ── Delta Lake ─────────────────────────────────────────────
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.databricks.delta.retentionDurationCheck.enabled", "false")
        .config("spark.delta.logStore.class", "org.apache.spark.sql.delta.storage.S3SingleDriverLogStore")

        # ── S3 / MinIO ─────────────────────────────────────────────
        .config("spark.hadoop.fs.s3a.endpoint",               S3_ENDPOINT)
        .config("spark.hadoop.fs.s3a.access.key",             S3_ACCESS_KEY)
        .config("spark.hadoop.fs.s3a.secret.key",             S3_SECRET_KEY)
        .config("spark.hadoop.fs.s3a.path.style.access",      "true")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")

        # ── Shuffle + performance ───────────────────────────────────
        .config("spark.sql.shuffle.partitions",                str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled",                  "true")   # AQE
        .config("spark.sql.adaptive.coalescePartitions.enabled","true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")

        # ── Schema Registry (Avro deserialization) ──────────────────
        .config("spark.kafka.schema.registry.url",
                os.environ.get("SCHEMA_REGISTRY_URL", "http://schema-registry:8081"))
    )

    if enable_streaming:
        builder = (
            builder
            .config("spark.streaming.stopGracefullyOnShutdown", "true")
            .config("spark.sql.streaming.checkpointLocation", CHECKPOINT)
            # Micro-batch: process up to 50K records per trigger
            .config("spark.sql.streaming.kafka.consumer.poll.ms", "512")
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
