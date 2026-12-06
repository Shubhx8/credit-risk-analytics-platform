-- Credit Risk Analytics & Portfolio Assessment
-- 03_highest_risk_segments_ranked.sql
-- Ranks high-volume (n >= 500) age x utilization segments by default rate using RANK().

WITH segmented AS (
    SELECT
        applicant_id,
        default_flag,
        CASE
            WHEN age < 30 THEN '18-29'
            WHEN age < 40 THEN '30-39'
            WHEN age < 50 THEN '40-49'
            WHEN age < 60 THEN '50-59'
            WHEN age < 70 THEN '60-69'
            ELSE '70+'
        END AS age_bracket,
        CASE
            WHEN revolving_utilization < 0.3 THEN 'low (<0.3)'
            WHEN revolving_utilization < 0.7 THEN 'medium (0.3-0.7)'
            ELSE 'high (>=0.7)'
        END AS utilization_bucket
    FROM applicants
),
segment_stats AS (
    SELECT
        age_bracket,
        utilization_bucket,
        COUNT(*)                                       AS n_applicants,
        SUM(default_flag)                              AS n_defaults,
        ROUND(100.0 * SUM(default_flag) / COUNT(*), 2) AS default_rate_pct
    FROM segmented
    GROUP BY age_bracket, utilization_bucket
    HAVING COUNT(*) >= 500          -- ignore segments too small to trust
)
SELECT
    age_bracket,
    utilization_bucket,
    n_applicants,
    n_defaults,
    default_rate_pct,
    RANK() OVER (ORDER BY default_rate_pct DESC) AS risk_rank
FROM segment_stats
ORDER BY risk_rank
LIMIT 10;
