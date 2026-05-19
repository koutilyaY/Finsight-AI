#!/usr/bin/env bash
# create_topics.sh — idempotent topic creation for FinSight ingestion layer
# Run once after docker-compose up, before starting producers.
#
# Usage:
#   bash scripts/create_topics.sh
#   KAFKA_BOOTSTRAP=kafka:9092 bash scripts/create_topics.sh

set -euo pipefail

KAFKA_BOOTSTRAP="${KAFKA_BOOTSTRAP:-localhost:9092}"
REPLICATION="${REPLICATION_FACTOR:-1}"    # 1 for dev, 3 for prod

echo ""
echo "Creating FinSight Kafka topics on ${KAFKA_BOOTSTRAP}"
echo "Replication factor: ${REPLICATION}"
echo ""

create_topic() {
  local topic=$1
  local partitions=$2
  local retention_ms=$3
  local max_bytes=$4
  local cleanup_policy=${5:-delete}

  if kafka-topics --bootstrap-server "${KAFKA_BOOTSTRAP}" \
      --describe --topic "${topic}" &>/dev/null; then
    echo "  ✓ [exists]  ${topic}"
    return
  fi

  kafka-topics \
    --bootstrap-server "${KAFKA_BOOTSTRAP}" \
    --create \
    --topic "${topic}" \
    --partitions "${partitions}" \
    --replication-factor "${REPLICATION}" \
    --config "retention.ms=${retention_ms}" \
    --config "max.message.bytes=${max_bytes}" \
    --config "cleanup.policy=${cleanup_policy}" \
    --config "compression.type=snappy"

  echo "  ✓ [created] ${topic} (partitions=${partitions}, retention=${retention_ms}ms)"
}

# ---------------------------------------------------------------------------
# Raw ingestion topics (Bronze layer landing zone)
# ---------------------------------------------------------------------------
echo "--- Raw ingestion topics ---"

# retention: 7 days | 12 partitions (high volume, 1M+ events/day)
create_topic "raw.news"                 12  604800000   1048576   "delete"
# retention: 3 days | 24 partitions (highest volume — one per symbol group)
create_topic "raw.market_ticks"         24  259200000   65536     "delete"
# retention: 30 days | 4 partitions (infrequent, large documents)
create_topic "raw.sec_filings"          4   2592000000  10485760  "delete"
# retention: 90 days | 4 partitions (quarterly events, large text)
create_topic "raw.earnings_transcripts" 4   7776000000  10485760  "delete"

# ---------------------------------------------------------------------------
# Dead letter queues — compact so failed records are deduplicated by key
# ---------------------------------------------------------------------------
echo ""
echo "--- Dead letter queue topics ---"

create_topic "raw.news.dlq"                  12  2592000000  10485760  "delete,compact"
create_topic "raw.market_ticks.dlq"          24  2592000000  1048576   "delete,compact"
create_topic "raw.sec_filings.dlq"           4   2592000000  10485760  "delete,compact"
create_topic "raw.earnings_transcripts.dlq"  4   2592000000  10485760  "delete,compact"

# ---------------------------------------------------------------------------
# Verify all topics exist
# ---------------------------------------------------------------------------
echo ""
echo "--- Verification ---"
kafka-topics --bootstrap-server "${KAFKA_BOOTSTRAP}" --list | grep "raw\." | sort

echo ""
echo "✅  All topics created successfully."
echo "    Open Kafdrop at http://localhost:9000 to inspect."
echo ""
