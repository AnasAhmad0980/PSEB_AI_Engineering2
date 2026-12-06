-- Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
-- Question: Which borough files the most 311 requests PER RESIDENT, and how
-- quickly are its requests closed?
-- Raw counts favour big boroughs, so we JOIN the cleaned requests to a
-- borough population lookup table (2020 Census) and normalise per 10,000 people.
SELECT
    r.borough,
    COUNT(*)                                              AS requests,
    p.population_2020,
    ROUND(COUNT(*) * 10000.0 / p.population_2020, 2)      AS requests_per_10k_residents,
    ROUND(100.0 * AVG(r.resolution_hours <= 24), 1)       AS pct_closed_within_24h,
    ROUND(AVG(CASE WHEN r.closed_date IS NULL THEN 1.0 ELSE 0 END) * 100, 2) AS pct_still_open
FROM requests AS r
JOIN borough_population AS p
  ON p.borough = r.borough
GROUP BY r.borough, p.population_2020
ORDER BY requests_per_10k_residents DESC;
