-- Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
-- Question: Among common complaint types (at least 200 requests), which take
-- the longest to close on average, and which agency handles them?
SELECT
    complaint_type,
    agency,
    COUNT(*)                                   AS requests,
    ROUND(AVG(resolution_hours), 1)            AS avg_hours,
    ROUND(100.0 * AVG(resolution_hours <= 24), 1) AS pct_closed_within_24h
FROM requests
WHERE resolution_hours IS NOT NULL
GROUP BY complaint_type, agency
HAVING COUNT(*) >= 200
ORDER BY avg_hours DESC
LIMIT 10;
