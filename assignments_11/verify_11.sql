-- Query 1: Raw table summary
SELECT
    COUNT(*) AS total_raw_rows,
    MAX(loaded_at) AS most_recent_loaded_at
FROM public.weather_raw;

-- total_raw_rows | most_recent_loaded_at
-- 366      | 2026-11-26 22:46:46.42941+00


-- Query 2: Enriched table summary
SELECT
    COUNT(*) AS total_enriched_rows,
    MAX(enriched_at) AS most_recent_enriched_at,
    ROUND(
        100.0 * (
            SELECT COUNT(*)
            FROM public.weather_enriched
            WHERE good_for_running = true
        ) / NULLIF(COUNT(*), 0),
        1
    ) AS percent_good_for_running
FROM public.weather_enriched;

-- Result — replace with actual SQL output:
-- total_enriched_rows | most_recent_enriched_at | percent_good_for_running
-- 366          | 2026-11-29 01:23:34.523251+00  | 32.8%
--
-- Timestamp reflection:
-- DEFAULT now() supplies a timestamp when a new row is inserted
-- without an explicit value for that column. It does not automatically
-- refresh the timestamp whenever an existing row is updated.
--
-- This run upserted existing raw dates without supplying loaded_at,
-- so their original loaded_at values should remain unchanged.
-- The latest raw timestamp could also belong to the later-dated
-- warmup insertion rather than to a historical weather observation.
--
-- The transform skipped every extracted date because enrichment
-- already existed. No enrichment rows were written, so enriched_at
-- should still reflect the earlier enrichment run.
-- Updating the system prompt alone does not regenerate stored summaries.
--
-- Good-day percentage reflection:
-- Approximately 32.8 percent is plausible for Las Vegas under this
-- classifier because extreme summer heat, rain, and strong winds can
-- make days unsuitable, even though many days are dry.
-- This percentage describes model predictions, not independently
-- verified running suitability, and includes one synthetic warmup day.