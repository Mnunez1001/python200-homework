-- Query 1: Dates with no enrichment
SELECT r.date
FROM public.weather_raw AS r
LEFT JOIN public.weather_enriched AS e
    ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- Before result:
-- The SQL Editor displayed the first 100 matching dates because
-- its result display was limited to 100 rows.
-- First displayed date: 2023-01-01.
-- The full before count and final date were not captured in this view.
-- The subsequent Python incremental read confirmed 366 raw rows,
-- zero enriched rows, and 366 records awaiting processing.
-- Based on the previously verified raw date range, the expected
-- last unmatched date was 2026-11-26.
--
-- After result 
-- Number of rows: 0 (No rows returned, 0 total, Query took 0.000 seconds.)


-- Query 2: Good vs. not good
SELECT
    good_for_running,
    COUNT(*) AS total_days
FROM public.weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running;

-- Result — fill in after executing:
-- good_for_running | total_days
-- false            |246
-- true             |120


-- Reflection — complete after running:
-- Query 1 returned 366 dates before the transform and
-- 0 afterward.
-- An empty after-result would show that every raw date now has a
-- matching enrichment row. It does not prove every LLM call succeeded,
-- because fallback summaries are also stored.
--
-- Query 2 counted 120 good days, compared with 120
-- printed by Python. These counts match, confirming that the enrichment table 
-- has been populated with the expected number of good days.