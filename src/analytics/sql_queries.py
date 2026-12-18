"""Module 5: ANSI-compatible SQL analytics queries for AdPulse.

These queries work identically on PostgreSQL (production/local server) and
SQLite (automated unit tests and local Parquet-SQL fallback when PostgreSQL
credentials have not been configured in `.env` yet).

Note: No revenue or eCPM calculations are performed because the dataset does
not contain actual revenue columns.
"""

POSTGRES_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS impressions (
        impression_id TEXT PRIMARY KEY,
        timestamp TIMESTAMP,
        campaign_id TEXT,
        publisher_id TEXT,
        device_type TEXT,
        os TEXT,
        browser TEXT,
        country TEXT,
        ad_format TEXT,
        ad_slot_position TEXT,
        session_depth DOUBLE PRECISION,
        session_depth_is_missing INTEGER,
        event_date DATE,
        event_hour INTEGER,
        day_of_week INTEGER,
        is_weekend INTEGER,
        click INTEGER NOT NULL,
        data_source TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_impressions_campaign ON impressions (campaign_id)",
    "CREATE INDEX IF NOT EXISTS idx_impressions_publisher ON impressions (publisher_id)",
    "CREATE INDEX IF NOT EXISTS idx_impressions_device ON impressions (device_type)",
    "CREATE INDEX IF NOT EXISTS idx_impressions_date ON impressions (event_date)",
)

ANALYTICS_QUERIES: dict[str, str] = {
    "overall": """
        SELECT
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr,
            COUNT(DISTINCT campaign_id) AS distinct_campaigns,
            COUNT(DISTINCT publisher_id) AS distinct_publishers,
            COUNT(DISTINCT event_date) AS active_days,
            MIN(data_source) AS data_source
        FROM impressions
    """,
    "by_campaign": """
        SELECT
            campaign_id,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY campaign_id
        ORDER BY ctr DESC, impressions DESC
    """,
    "by_publisher": """
        SELECT
            publisher_id,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY publisher_id
        ORDER BY ctr DESC, impressions DESC
    """,
    "by_device": """
        SELECT
            device_type,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY device_type
        ORDER BY impressions DESC
    """,
    "by_ad_format": """
        SELECT
            ad_format,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY ad_format
        ORDER BY ctr DESC, impressions DESC
    """,
    "by_hour": """
        SELECT
            event_hour,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY event_hour
        ORDER BY event_hour ASC
    """,
    "by_date": """
        SELECT
            event_date,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY event_date
        ORDER BY event_date ASC
    """,
    "by_device_format": """
        SELECT
            device_type,
            ad_format,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY device_type, ad_format
        ORDER BY ctr DESC, impressions DESC
    """,
    "by_campaign_publisher": """
        SELECT
            campaign_id,
            publisher_id,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY campaign_id, publisher_id
        HAVING COUNT(*) >= 100
        ORDER BY ctr DESC, impressions DESC
        LIMIT 25
    """,
    "by_country": """
        SELECT
            country,
            COUNT(*) AS impressions,
            SUM(click) AS clicks,
            CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
        FROM impressions
        GROUP BY country
        ORDER BY impressions DESC
    """,
    "data_quality": """
        SELECT
            COUNT(*) AS total_rows,
            SUM(CASE WHEN session_depth_is_missing = 1 THEN 1 ELSE 0 END) AS missing_session_depth,
            SUM(CASE WHEN browser = 'unknown' THEN 1 ELSE 0 END) AS unknown_browser,
            SUM(CASE WHEN country = 'unknown' OR country = 'UNKNOWN' THEN 1 ELSE 0 END) AS unknown_country,
            SUM(CASE WHEN click = 1 THEN 1 ELSE 0 END) AS total_clicks,
            SUM(CASE WHEN click = 0 THEN 1 ELSE 0 END) AS total_non_clicks,
            COUNT(DISTINCT data_source) AS distinct_sources,
            MIN(data_source) AS data_source
        FROM impressions
    """,
}
