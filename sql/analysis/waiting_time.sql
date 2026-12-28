-- Does a longer wait mean more no-shows?
SELECT
    CASE
        WHEN lead_days = 0   THEN '0. same day'
        WHEN lead_days <= 7  THEN '1. up to 1 week'
        WHEN lead_days <= 14 THEN '2. 1 to 2 weeks'
        WHEN lead_days <= 30 THEN '3. 2 to 4 weeks'
        ELSE                      '4. over 30 days'
    END                              AS waiting_time,
    count(*)                         AS visits,
    round(100 * avg(no_show), 1)     AS no_show_pct
FROM appointments
GROUP BY waiting_time
ORDER BY waiting_time;
