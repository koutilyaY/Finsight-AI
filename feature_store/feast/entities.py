"""
feast/entities.py

Feast Entity definitions — the join keys used to look up features.
Entities are the "who" or "what" a feature describes.

In FinSight:
  symbol_entity:  a stock ticker (AAPL, MSFT, NVDA ...)
  cik_entity:     SEC Central Index Key for filing-based features
  event_entity:   a unique news/filing event (for event-level features)

Interview talking point:
  "Entities define how Feast performs point-in-time correct joins. When
   training an XGBoost model, I pass a DataFrame of (symbol, event_timestamp)
   pairs and Feast automatically joins features 'as of' that timestamp —
   preventing future leakage. Without this, you'd accidentally use tomorrow's
   sentiment to predict today's price move."
"""
from feast import Entity
from feast.value_type import ValueType


symbol_entity = Entity(
    name="symbol",
    value_type=ValueType.STRING,
    description=(
        "Stock ticker symbol. Primary join key for all market and sentiment features. "
        "Examples: AAPL, MSFT, NVDA."
    ),
    tags={
        "team":   "data-engineering",
        "domain": "market",
        "pii":    "false",
    },
)

cik_entity = Entity(
    name="cik",
    value_type=ValueType.STRING,
    description=(
        "SEC Central Index Key — unique identifier for SEC EDGAR filers. "
        "Join key for filing-based features. Zero-padded to 10 digits."
    ),
    tags={
        "team":   "data-engineering",
        "domain": "regulatory",
        "pii":    "false",
    },
)

event_entity = Entity(
    name="event_id",
    value_type=ValueType.STRING,
    description=(
        "Unique news or filing event identifier. Used for event-level features "
        "such as per-article sentiment and embedding vectors."
    ),
    tags={
        "team":   "data-engineering",
        "domain": "nlp",
        "pii":    "false",
    },
)
