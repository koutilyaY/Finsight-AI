-- gold/dbt_project/models/marts/gold_anomaly_signals.sql
--
-- Gold Layer: Aggregated anomaly signal table.
-- Primary input for the XGBoost + Isolation Forest anomaly detector in the AI layer.
--
-- Combines:
--   - Price Z-score anomalies from Silver market ticks
--   - Sentiment-price divergence from gold_symbol_sentiment
--   - Volume spikes
--   - Intraday volatility (high-low range relative to price)
--
-- One row per (symbol, candle_ts = 1 minute).

{{
    config(
        materialized='incremental',
        unique_key='surrogate_key',
        cluster_by=['symbol', 'is_anomaly_candidate'],
    )
}}

WITH

ticks AS (
    SELECT *
    FROM {{ source('silver', 'market_ticks') }}
    {% if is_incremental() %}
    WHERE silver_processed_at >= DATEADD(HOUR, -{{ var('lookback_hours') }}, CURRENT_TIMESTAMP())
    {% endif %}
),

candles AS (
    SELECT *
    FROM {{ source('silver', 'market_candles_1min') }}
    {% if is_incremental() %}
    WHERE silver_processed_at >= DATEADD(HOUR, -{{ var('lookback_hours') }}, CURRENT_TIMESTAMP())
    {% endif %}
),

sentiment AS (
    SELECT *
    FROM {{ ref('gold_symbol_sentiment') }}
    {% if is_incremental() %}
    WHERE gold_processed_at >= DATEADD(HOUR, -{{ var('lookback_hours') }}, CURRENT_TIMESTAMP())
    {% endif %}
),

-- Aggregate Z-score anomaly flags per candle
tick_anomalies AS (
    SELECT
        symbol,
        DATE_TRUNC('minute', tick_timestamp)              AS candle_ts,
        MAX(ABS(price_z_score))                           AS max_z_score,
        SUM(CASE WHEN is_price_anomaly THEN 1 ELSE 0 END) AS anomaly_tick_count,
        COUNT(*)                                          AS total_tick_count,
        AVG(price_z_score)                                AS avg_z_score
    FROM ticks
    GROUP BY symbol, DATE_TRUNC('minute', tick_timestamp)
),

-- Join candles with anomaly counts and sentiment
enriched AS (
    SELECT
        c.symbol,
        c.candle_ts,
        CAST(c.candle_ts AS DATE)               AS event_date,
        c.year, c.month, c.day,

        -- OHLCV
        c.open, c.high, c.low, c.close, c.volume,
        c.candle_return_pct,

        -- Volatility: intraday range as % of price
        (c.high - c.low) / NULLIF(c.close, 0) * 100  AS intraday_range_pct,

        -- Z-score anomaly signals
        COALESCE(t.max_z_score,       0)         AS max_z_score,
        COALESCE(t.avg_z_score,       0)         AS avg_z_score,
        COALESCE(t.anomaly_tick_count, 0)        AS anomaly_tick_count,
        COALESCE(t.total_tick_count,   1)        AS total_tick_count,
        COALESCE(t.anomaly_tick_count, 0) * 1.0
          / NULLIF(t.total_tick_count, 0)        AS anomaly_tick_ratio,

        -- Volume spike: compare to candle_count (proxy for avg volume)
        c.volume / NULLIF(c.avg_mid_price, 0)   AS dollar_volume,

        -- Sentiment features (joined from daily gold)
        s.sentiment_index,
        s.sentiment_price_divergence,
        s.total_articles                         AS articles_today,
        s.source_count,

        -- Composite anomaly flag for fast filtering
        CASE WHEN
            ABS(COALESCE(t.max_z_score, 0)) > 3.0
            OR ABS(c.candle_return_pct) > 2.0
            OR (c.high - c.low) / NULLIF(c.close, 0) > 0.03   -- 3% intraday range
        THEN TRUE ELSE FALSE END                 AS is_anomaly_candidate

    FROM candles c
    LEFT JOIN tick_anomalies t
        ON c.symbol = t.symbol AND c.candle_ts = t.candle_ts
    LEFT JOIN sentiment s
        ON c.symbol = s.symbol AND CAST(c.candle_ts AS DATE) = s.event_date
),

final AS (
    SELECT
        {{ dbt_utils.generate_surrogate_key(['symbol', 'candle_ts']) }} AS surrogate_key,
        *,
        CURRENT_TIMESTAMP()  AS gold_processed_at
    FROM enriched
)

SELECT * FROM final
