#!/usr/bin/env python3
"""
Register all FinSight Avro schemas with the Schema Registry.

Run once after docker-compose up, before starting producers.
Idempotent — safe to re-run; Schema Registry deduplicates identical schemas.

Usage:
    python scripts/register_schemas.py
    python scripts/register_schemas.py --registry http://schema-registry:8081
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests


SCHEMAS = [
    # (schema_file, subject_name)
    # Subject naming convention: <topic>-value  (standard Confluent pattern)
    ("schemas/news_event.avsc",         "raw.news-value"),
    ("schemas/market_tick.avsc",        "raw.market_ticks-value"),
    ("schemas/sec_filing.avsc",         "raw.sec_filings-value"),
    ("schemas/earnings_transcript.avsc","raw.earnings_transcripts-value"),
]


def wait_for_registry(base_url: str, timeout_s: int = 60) -> None:
    """Poll until Schema Registry is ready or timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = requests.get(f"{base_url}/subjects", timeout=3)
            if resp.status_code == 200:
                print(f"✓ Schema Registry is up at {base_url}")
                return
        except requests.ConnectionError:
            pass
        print("  Waiting for Schema Registry...")
        time.sleep(3)
    raise TimeoutError(f"Schema Registry not ready after {timeout_s}s")


def register_schema(base_url: str, subject: str, schema_path: str) -> int:
    """
    POST schema to Schema Registry. Returns the schema ID.
    Uses FULL_TRANSITIVE compatibility — schema evolution is explicit.
    """
    schema_str = Path(schema_path).read_text()
    payload = {"schema": schema_str, "schemaType": "AVRO"}

    resp = requests.post(
        f"{base_url}/subjects/{subject}/versions",
        headers={"Content-Type": "application/vnd.schemaregistry.v1+json"},
        data=json.dumps(payload),
        timeout=10,
    )

    if resp.status_code in (200, 201):
        schema_id = resp.json()["id"]
        print(f"  ✓ {subject} → schema_id={schema_id}")
        return schema_id
    else:
        print(f"  ✗ {subject}: HTTP {resp.status_code} — {resp.text}")
        sys.exit(1)


def set_compatibility(base_url: str, subject: str, level: str = "FULL_TRANSITIVE") -> None:
    """Set per-subject compatibility level."""
    resp = requests.put(
        f"{base_url}/config/{subject}",
        headers={"Content-Type": "application/vnd.schemaregistry.v1+json"},
        data=json.dumps({"compatibility": level}),
        timeout=10,
    )
    if resp.status_code == 200:
        print(f"    Compatibility set to {level}")
    else:
        print(f"    Warning: could not set compatibility — {resp.text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register FinSight Avro schemas")
    parser.add_argument(
        "--registry",
        default="http://localhost:8081",
        help="Schema Registry base URL",
    )
    args = parser.parse_args()

    print(f"\nRegistering schemas with {args.registry}\n")
    wait_for_registry(args.registry)

    for schema_file, subject in SCHEMAS:
        print(f"Registering {schema_file} as subject '{subject}'")
        register_schema(args.registry, subject, schema_file)
        set_compatibility(args.registry, subject)

    print(f"\n✅ All {len(SCHEMAS)} schemas registered successfully.\n")

    # Verify
    resp = requests.get(f"{args.registry}/subjects", timeout=5)
    registered = resp.json()
    print("Registered subjects:", json.dumps(registered, indent=2))


if __name__ == "__main__":
    main()
