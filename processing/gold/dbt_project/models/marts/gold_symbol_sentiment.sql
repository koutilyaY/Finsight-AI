-- gold/dbt_project/models/marts/gold_symbol_sentiment.sql
--
-- Gold Layer: Per-symbol daily sentiment + price correlation.
--
-- This is the primary ML feature table consumed by the AI agents:
--   - RAG Agent: "What was market sentiment on AAPL last week?"
--   - Anomaly Agent: "Divergence between sentiment and price movement?"
--   - Report Agent: Summary stats per symbol per period
--
-- Joins Silver news sentiment with Silver market candles.
-- Produces one row per (symbol, date).
--
-- Incremental strategy: only process rows where event_date >= lookback window.
-- Full refresh: dbt run --full-refresh --models gold_symbol_sentiment

{{
    config(
        materialized='incremental',
        unique_key='surrogate_key',
        partition_by={
            "field": "event_date",
            "data_type": "date",
            "granularity": "day"
        },
        cluster_by=["symbol"],
        post_hook="{{ optimize_delta(this) }}"
    )
}}

WITH

-- ── Source: Silver news with FinBERT sentiment ────────────────────────────
news_base AS (
    SELECT
        n.event_id,
        n.symbol,
        CAST(n.published_at AS DATE)     AS event_date,
        n.source,
        n.title,
        n.sentiment_label,
        n.sentiment_score,
        n.published_at,
        n.silver_processed_at
    FROM {{ source('silver', 'news') }} n
    -- Explode the symbols array: one row per (article, symbol)
    LATERAL VIEW EXPLODE(n.symbols) AS symbol
    WHERE
        n.symbol IS NOT NULL
        AND n.sentiment_label IS NOT NULL
        AND n.sentiment_score >= {{ var('finbert_confidence_threshold') }}
        {% if is_incremental() %}
            AND n.silver_processed_at >= DATEADD(HOUR, -{{ var('lookback_hours') }}, CURRENT_TIMESTAMP())
        {% endif %}
),

-- ── Sentiment aggregation per symbol per day ───────────────────────────────
sentiment_agg AS (
    SELECT
        symbol,
        event_date,

        -- Article counts
        COUNT(*)                                             AS total_articles,
        SUM(CASE WHEN sentiment_label = 'positive' THEN 1 ELSE 0 END) AS positive_count,
        SUM(CASE WHEN sentiment_label = 'negative' THEN 1 ELSE 0 END) AS negative_count,
        SUM(CASE WHEN sentiment_label = 'neutral'  THEN 1 ELSE 0 END) AS neutral_count,

        -- Sentiment score stats
        AVG(sentiment_score)                                 AS avg_sentiment_score,
        MAX(sentiment_score)                                 AS max_sentiment_score,
        STDDEV(sentiment_score)                              AS stddev_sentiment_score,

        -- Composite sentiment index: (pos - neg) / total, range [-1, 1]
        (
            SUM(CASE WHEN sentiment_label = 'positive' THEN sentiment_score ELSE 0 END)
            - SUM(CASE WHEN sentiment_label = 'negative' THEN sentiment_score ELSE 0 END)
        ) / NULLIF(COUNT(*), 0)                              AS sentiment_index,

        -- Source diversity (more sources = more reliable signal)
        COUNT(DISTINCT source)                               AS source_count,

        MAX(published_at)                                    AS latest_article_at

    FROM news_base
    GROUP BY symbol, event_date
),

-- ── Source: Silver 1-minute candles aggregated to daily OHLCV ────────────
market_daily AS (
    SELECT
        symbol,
        CAST(candle_ts AS DATE)  AS event_date,
        FIRST(open  ORDER BY candle_ts ASC)   AS day_open,
        MAX(high)                              AS day_high,
        MIN(low)                              AS day_low,
        LAST(close  ORDER BY candle_ts ASC)   AS day_close,
        SUM(volume)                           AS day_volume,
        AVG(avg_mid_price)                    AS avg_mid_price,
        SUM(CASE WHEN tick_count > 0 THEN 1 ELSE 0 END) AS candle_count,
        -- Day return
        (LAST(close ORDER BY candle_ts ASC) - FIRST(open ORDER BY candle_ts ASC))
        / NULLIF(FIRST(open ORDER BY candle_ts ASC), 0) * 100  AS day_return_pct

    FROM {{ source('silver', 'market_candles_1min') }}
    {% if is_incremental() %}
    WHERE silver_processed_at >= DATEADD(HOUR, -{{ var('lookback_hours') }}, CURRENT_TIMESTAMP())
    {% endif %}
    GROUP BY symbol, CAST(candle_ts AS DATE)
),

-- ── Join sentiment + price ─────────────────────────────────────────────────
joined AS (
    SELECT
        s.symbol,
        s.event_date,
        s.total_articles,
        s.positive_count,
        s.negative_count,
        s.neutral_count,
        s.avg_sentiment_score,
        s.max_sentiment_score,
        s.stddev_sentiment_score,
        s.sentiment_index,
        s.source_count,
        s.latest_article_at,

        m.day_open,
        m.day_high,
        m.day_low,
        m.day_close,
        m.day_volume,
        m.avg_mid_price,
        m.day_return_pct,

        -- Key signal: sentiment vs. price divergence
        -- Positive sentiment + negative return = potential buying opportunity signal
        -- Used as a feature in the ML anomaly detector
        s.sentiment_index - (m.day_return_pct / 100.0) AS sentiment_price_divergence

    FROM sentiment_agg s
    LEFT JOIN market_daily m
        ON s.symbol = m.symbol AND s.event_date = m.event_date
),

-- ── Final Gold output ─────────────────────────────────────────────────────
final AS (
    SELECT
        {{ dbt_utils.generate_surrogate_key(['symbol', 'event_date']) }} AS surrogate_key,
        *,
        CURRENT_TIMESTAMP() AS gold_processed_at

    FROM joined
)

SELECT * FROM final
