-- AdPulse Advertising Analytics SQL Reference (PostgreSQL)
-- Note: Revenue and eCPM are intentionally excluded because the dataset
-- does not contain actual revenue information.

-- 1. Overall advertising performance
SELECT
    COUNT(*) AS impressions,
    SUM(click) AS clicks,
    CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr,
    COUNT(DISTINCT campaign_id) AS distinct_campaigns,
    COUNT(DISTINCT publisher_id) AS distinct_publishers,
    COUNT(DISTINCT event_date) AS active_days,
    MIN(data_source) AS data_source
FROM impressions;

-- 2. Campaign performance (highest CTR first)
SELECT
    campaign_id,
    COUNT(*) AS impressions,
    SUM(click) AS clicks,
    CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
FROM impressions
GROUP BY campaign_id
ORDER BY ctr DESC, impressions DESC;

-- 3. Publisher performance
SELECT
    publisher_id,
    COUNT(*) AS impressions,
    SUM(click) AS clicks,
    CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
FROM impressions
GROUP BY publisher_id
ORDER BY ctr DESC, impressions DESC;

-- 4. Device performance
SELECT
    device_type,
    COUNT(*) AS impressions,
    SUM(click) AS clicks,
    CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
FROM impressions
GROUP BY device_type
ORDER BY impressions DESC;

-- 5. Hourly trend
SELECT
    event_hour,
    COUNT(*) AS impressions,
    SUM(click) AS clicks,
    CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
FROM impressions
GROUP BY event_hour
ORDER BY event_hour ASC;

-- 6. Daily trend
SELECT
    event_date,
    COUNT(*) AS impressions,
    SUM(click) AS clicks,
    CAST(SUM(click) AS DOUBLE PRECISION) / NULLIF(COUNT(*), 0) AS ctr
FROM impressions
GROUP BY event_date
ORDER BY event_date ASC;

-- 7. Top campaign x publisher combinations (min 100 impressions)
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
LIMIT 25;

-- 8. Data quality checks
SELECT
    COUNT(*) AS total_rows,
    SUM(CASE WHEN session_depth_is_missing = 1 THEN 1 ELSE 0 END) AS missing_session_depth,
    SUM(CASE WHEN browser = 'unknown' THEN 1 ELSE 0 END) AS unknown_browser,
    SUM(CASE WHEN country = 'unknown' OR country = 'UNKNOWN' THEN 1 ELSE 0 END) AS unknown_country,
    COUNT(DISTINCT data_source) AS distinct_sources,
    MIN(data_source) AS data_source
FROM impressions;
