-- Portfolio questions answered in SQL before any modelling.
-- explore.py loads the CSV into an in-memory SQLite table called "clients"
-- and runs each query below. defaulted = 1 means the client missed the next payment.

-- name: portfolio_overview
SELECT COUNT(*)                          AS clients,
       SUM(defaulted)                    AS defaults,
       ROUND(100.0 * AVG(defaulted), 2)  AS default_rate_pct,
       ROUND(AVG(credit_limit))          AS avg_credit_limit
FROM clients;

-- name: default_by_repayment_status
SELECT CASE
         WHEN status_sep <= 0 THEN '0 - not late'
         WHEN status_sep = 1  THEN '1 month late'
         WHEN status_sep = 2  THEN '2 months late'
         ELSE '3+ months late'
       END                               AS repayment_status,
       COUNT(*)                          AS clients,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)        AS share_of_clients_pct,
       ROUND(100.0 * AVG(defaulted), 1)                          AS default_rate_pct,
       ROUND(100.0 * SUM(defaulted) / SUM(SUM(defaulted)) OVER (), 1) AS share_of_defaults_pct
FROM clients
GROUP BY repayment_status
ORDER BY repayment_status;

-- name: default_by_limit_quintile
WITH ranked AS (
  SELECT credit_limit, defaulted,
         NTILE(5) OVER (ORDER BY credit_limit, id) AS quintile
  FROM clients
)
SELECT quintile,
       MIN(credit_limit)                 AS min_limit,
       MAX(credit_limit)                 AS max_limit,
       COUNT(*)                          AS clients,
       ROUND(100.0 * AVG(defaulted), 1)  AS default_rate_pct
FROM ranked
GROUP BY quintile
ORDER BY quintile;

-- name: default_by_months_late_in_last_six
WITH late AS (
  SELECT defaulted,
         (status_sep > 0) + (status_aug > 0) + (status_jul > 0)
       + (status_jun > 0) + (status_may > 0) + (status_apr > 0) AS months_late
  FROM clients
)
SELECT months_late,
       COUNT(*)                          AS clients,
       ROUND(100.0 * AVG(defaulted), 1)  AS default_rate_pct
FROM late
GROUP BY months_late
ORDER BY months_late;
