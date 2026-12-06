-- Credit Risk Analytics & Portfolio Assessment
-- 05_portfolio_summary_kpis.sql
-- Produces top-line portfolio health KPIs across the 149,390 cleaned applicants.

SELECT
    COUNT(*)                                          AS total_applicants,
    SUM(default_flag)                                 AS total_defaults,
    ROUND(100.0 * SUM(default_flag) / COUNT(*), 2)    AS portfolio_default_rate_pct,
    ROUND(AVG(age), 1)                                AS avg_applicant_age,
    ROUND(AVG(monthly_income), 0)                     AS avg_monthly_income,
    ROUND(AVG(revolving_utilization), 3)              AS avg_revolving_utilization,
    ROUND(AVG(debt_ratio), 3)                          AS avg_debt_ratio,
    SUM(CASE WHEN late_90_plus_count > 0 THEN 1 ELSE 0 END) AS applicants_with_90plus_late_history
FROM applicants;
