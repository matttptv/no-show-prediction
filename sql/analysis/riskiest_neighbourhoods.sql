-- Neighbourhoods with the highest no-show rate, among those with enough visits to trust.
SELECT
    rank() OVER (ORDER BY avg(no_show) DESC) AS position,
    neighbourhood,
    count(*)                                 AS visits,
    round(100 * avg(no_show), 1)             AS no_show_pct
FROM appointments
GROUP BY neighbourhood
HAVING count(*) >= 500
ORDER BY position
LIMIT 10;
